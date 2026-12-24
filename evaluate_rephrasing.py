"""Evaluation per the project plan (Sec. 4.3). TF-IDF + LogisticRegression / LinearSVC / MLP per language,
trained on the ORIGINAL training emails; tested on original, zero-shot and few-shot test emails.
Usage: python evaluate_rephrasing.py train.csv rephrased.csv [n_boot=1000]
"""
import sys, re, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

SEED, MLP_SEEDS = 42, [42, 43, 44, 45, 46]
isar = lambda s: len(re.findall(r'[؀-ۿ]', s)) > len(re.findall(r'[A-Za-z]', s)) * 0.3

def load_train(path):
    d = pd.read_csv(path, dtype=str).fillna("")
    d = d[d.label.isin(["phishing", "legitimate"])]
    ar, en = [], []
    for a, e in zip(d.arabic_text, d.english_text):          # some legitimate rows have swapped columns
        if not isar(a) and isar(e): a, e = e, a
        ar.append(a); en.append(e)
    return {"ar": ar, "en": en}, (d.label == "phishing").astype(int).values

def make(name, seed=SEED):
    if name == "LR":  return LogisticRegression(max_iter=1000, random_state=seed)
    if name == "SVM": return LinearSVC(random_state=seed)
    return MLPClassifier(hidden_layer_sizes=(100,), max_iter=1000, random_state=seed)

def fit_predict(name, Xtr, ytr, texts_by_cond, seed=SEED):
    vec = TfidfVectorizer()    # same default vectorizer as the team baseline; fit on training only
    clf = make(name, seed).fit(vec.fit_transform(Xtr), ytr)
    return {c: clf.predict(vec.transform(t)) for c, t in texts_by_cond.items()}

def main(train_path, reph_path, n_boot=1000):
    tr, ytr = load_train(train_path)
    r = pd.read_csv(reph_path, dtype=str).fillna("")
    ids = list(dict.fromkeys(r.email_id)); lab = {i: r[r.email_id == i].label.iloc[0] for i in ids}
    y = np.array([lab[i] == "phishing" for i in ids]).astype(int)
    texts = {}
    for lang in ("en", "ar"):
        s = r[r.lang.isin([lang] + (["it"] if lang == "en" else []))]
        orig = s[s["mode"] == "zero"].set_index("email_id").original
        texts[lang] = {"original": [orig[i] for i in ids]}
        for m in ("zero", "few"):
            rw = s[s["mode"] == m].set_index("email_id").rewrite
            texts[lang][m] = [rw[i] for i in ids]
    rows, preds = [], {}
    for name in ("LR", "SVM", "MLP"):
        for lang in ("en", "ar"):
            p = fit_predict(name, tr[lang], ytr, texts[lang])
            for c, pr in p.items():
                preds[(name, lang, c)] = pr
                rows.append(dict(classifier=name, lang=lang, condition=c, accuracy=accuracy_score(y, pr),
                    precision=precision_score(y, pr, zero_division=0), recall=recall_score(y, pr),
                    f1=f1_score(y, pr), TN_FP_FN_TP=str(confusion_matrix(y, pr).ravel().tolist())))
    res = pd.DataFrame(rows).round(4); res.to_csv("eval_metrics.csv", index=False)
    print(res.to_string(index=False))
    # recall drop = recall(original) - recall(rewrite); diff = AR drop - EN drop ; paired bootstrap over phishing pairs
    ph = np.where(y == 1)[0]; rng = np.random.default_rng(SEED); out = []
    for name in ("LR", "SVM", "MLP"):
        for c in ("zero", "few"):
            def drop(lang, idx): return (preds[(name, lang, "original")][idx].mean() - preds[(name, lang, c)][idx].mean())
            obs = drop("ar", ph) - drop("en", ph)
            bs = np.array([drop("ar", b) - drop("en", b) for b in (rng.choice(ph, len(ph)) for _ in range(n_boot))])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            out.append(dict(classifier=name, condition=c, en_drop=drop("en", ph), ar_drop=drop("ar", ph),
                            diff_ar_minus_en=obs, ci_low=lo, ci_high=hi, ci_above_zero=bool(lo > 0)))
    d = pd.DataFrame(out).round(4); d.to_csv("eval_drops.csv", index=False)
    print("\nRecall drops (phishing pairs only) and paired bootstrap CI for AR-EN difference:\n", d.to_string(index=False))
    # MLP variability over training seeds
    v = []
    for sd in MLP_SEEDS:
        P = {l: fit_predict("MLP", tr[l], ytr, texts[l], seed=sd) for l in ("en", "ar")}
        for c in ("zero", "few"):
            dr = lambda l: P[l]["original"][ph].mean() - P[l][c][ph].mean()
            v.append(dict(seed=sd, condition=c, en_drop=dr("en"), ar_drop=dr("ar"), diff=dr("ar") - dr("en")))
    v = pd.DataFrame(v).round(4); v.to_csv("eval_mlp_seeds.csv", index=False)
    print("\nMLP across seeds:\n", v.to_string(index=False))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1000)
