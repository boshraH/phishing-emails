import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


train = pd.read_csv("train_fixed.csv")
test = pd.read_csv("test_fixed.csv")


required_columns = {
    "arabic_text",
    "english_text",
    "label"
}

missing_columns = required_columns - set(train.columns)

if missing_columns:
    raise ValueError(f"Missing columns in train.csv: {missing_columns}")

missing_columns = required_columns - set(test.columns)

if missing_columns:
    raise ValueError(f"Missing columns in test.csv: {missing_columns}")


expected_labels = {"legitimate", "phishing"}

if set(train["label"].unique()) != expected_labels:
    raise ValueError(
        f"Unexpected labels in train.csv: {train['label'].unique()}"
    )

if set(test["label"].unique()) != expected_labels:
    raise ValueError(
        f"Unexpected labels in test.csv: {test['label'].unique()}"
    )
base_models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Linear SVM": LinearSVC(
        random_state=42
    ),

    "MLP": MLPClassifier(
        hidden_layer_sizes=(100,),
        max_iter=1000,
        random_state=42
    )
}

label_order = ["legitimate", "phishing"]


def run_language(language_name, text_column):
    print("\n" + "=" * 70)
    print(f"{language_name.upper()} - ORIGINAL DATA")
    print("=" * 70)

    X_train = train[text_column].fillna("").astype(str)
    X_test = test[text_column].fillna("").astype(str)

    y_train = train["label"]
    y_test = test["label"]

    language_results = []

    for model_name, base_model in base_models.items():

     
        classifier = clone(base_model)

        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer()),
            ("classifier", classifier)
        ])

       
        pipeline.fit(X_train, y_train)

       
        predictions = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        precision = precision_score(
            y_test,
            predictions,
            pos_label="phishing",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            pos_label="phishing",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            pos_label="phishing",
            zero_division=0
        )

        cm = confusion_matrix(
            y_test,
            predictions,
            labels=label_order
        )

        tn, fp, fn, tp = cm.ravel()

        print(f"\nModel: {model_name}")
        print(f"Accuracy : {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall   : {recall:.4f}")
        print(f"F1-score : {f1:.4f}")

        print("\nConfusion Matrix")
        print("Rows/columns order: legitimate, phishing")
        print(cm)

        print("\nClassification Report")
        print(classification_report(
            y_test,
            predictions,
            labels=label_order,
            zero_division=0
        ))

        language_results.append({
            "language": language_name,
            "model": model_name,
            "setting": "Original",
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp
        })

    return language_results



arabic_results = run_language(
    "Arabic",
    "arabic_text"
)

english_results = run_language(
    "English",
    "english_text"
)

results = arabic_results + english_results

results_df = pd.DataFrame(results)

results_df.to_csv(
    "original_baseline_metrics_fixed.csv",
    index=False
)

print("\nResults were saved in
:")
print("original_baseline_metrics_fixed.csv")