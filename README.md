# Robustness of Phishing Detectors to LLM Rephrasing: Arabic vs. English

Code and data for the CS6104 (Research Methods in AI)  Umm Al-Qura University.
Authors: Bushra Hussain Althaqafi, Dhai Alqahtani, Najaa Almeflahi.

## What this project tests

**Question:** after an LLM rewrites phishing emails, do trained detectors lose more phishing recall on Arabic than on English?

**Hypothesis (H1):** the Arabic recall drop is larger than the English drop (difference > 0).

**Setup in one paragraph:** three TF-IDF classifiers (Logistic Regression, Linear SVM, MLP) are trained separately for each language on the original training emails only. They are tested on 30 phishing and 30 legitimate test emails in three versions: Original, Zero-shot rewrite, Few-shot rewrite. The recall drop is recall(original) minus recall(rewrite). The main quantity is the Arabic drop minus the English drop, with a 95% paired-bootstrap confidence interval.

**Main result:** the Arabic drop was clearly larger in 3 of 6 settings, so H1 has partial support.

```

### data/
| File | Content |
|---|---|
| `train_fixed.csv` | 238 training pairs (120 phishing, 118 legitimate), columns fixed |
| `test_fixed.csv` | 60 test pairs (30 phishing, 30 legitimate), columns fixed |
| `rephrased_test_zero_few_reviewed.csv` | the 240 rewrites (60 pairs x 2 languages x zero-shot/few-shot) |

### code/
| Script | What it does |
|---|---|
| `fix_columns.py` | Swaps the Arabic and English columns back for rows where they were reversed (118 train rows, 30 test rows). Run once on the raw files. |
| `baseline_fixed.py` | Trains the three classifiers on the original emails and reports accuracy, precision, recall and F1 on the original test set (paper Table 1). |
| `evaluate_rephrasing.py` | Tests the same classifiers on the rewrites, computes recall drops, the Arabic-minus-English difference, the paired bootstrap (1000 resamples, seed 42) and the MLP seed check (seeds 42-46) (paper Tables 2-4). |


## How to run

Requirements: Python 3 with `numpy`, `pandas`, `scikit-learn` (`pip install -r requirements.txt`).


# 1. Baseline on original emails (run from the data folder)
cd data
python ../code/baseline_fixed.py

# 2. Rewrite evaluation: recall drops, differences, bootstrap, MLP seeds
python ../code/evaluate_rephrasing.py train_fixed.csv rephrased_test_zero_few_reviewed.csv 1000

python arnorm.py
```

`fix_columns.py` is only needed if you start from the raw corpus files:
`python fix_columns.py train.csv train_fixed.csv` (same for the test file).

## About the rewrites

All 240 rewrites were produced by Claude (`claude-sonnet-5-5`) through the Claude chat interface, in one pass, using the zero-shot and few-shot prompts given in Section 3.3 of the paper. No API script was used, and no rewrite was edited by hand. The interface does not expose temperature or seed, so the rewrites cannot be reproduced exactly.

## Data source and license

The data come from the English/Arabic Phishing Email Corpus (APEC), Salloum et al. (2023), human-translated, from the IWSPA-AP 2018 data:
https://www.kaggle.com/datasets/saidasalloum/englisharabic-phishing-email-corpus

License: CC BY-NC-SA 4.0. We used it for non-commercial academic research only, and the files here keep the same license. The emails come from public corpora and may contain names or contact details. Do not use them for anything other than research on phishing detection.



