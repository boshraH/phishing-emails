"""Swap arabic_text/english_text back for rows where the columns are reversed (the legitimate rows in train.csv/test.csv).
Usage: python fix_columns.py train.csv train_fixed.csv   (same for test.csv)"""
import sys, re, pandas as pd
isar = lambda s: len(re.findall(r'[؀-ۿ]', s)) > len(re.findall(r'[A-Za-z]', s)) * 0.3
d = pd.read_csv(sys.argv[1]).fillna("")
sw = ~d.arabic_text.map(isar) & d.english_text.map(isar)
d.loc[sw, ["arabic_text", "english_text"]] = d.loc[sw, ["english_text", "arabic_text"]].values
d.to_csv(sys.argv[2], index=False, encoding="utf-8-sig"); print(sw.sum(), "rows swapped ->", sys.argv[2])
