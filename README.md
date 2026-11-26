# Late Delivery Early-Warning (Olist)

Predicts whether an Olist order will be delivered late, using only information available when the order is placed. Compares logistic regression and random forest and recommends one to power an early-warning alert for the logistics team. Recommended model: random forest with a 0.35 cutoff (catches 78.7% of late orders on the test set).

## Install
```
pip install -r requirements.txt
```

## Data
1. Download the Brazilian E-Commerce (Olist) dataset from Kaggle: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
2. Unzip it and put the CSV files in the `data/` folder. Don't rename them. (The CSVs are not committed because of their size.)

The script loads the CSVs into SQLite and pulls one row per delivered order with a SQL query (see section 1 of `late_delivery.py`). Expected result: 96,470 orders, 8.1% late.

## Run
```
python late_delivery.py
```
Runtime is about 30 seconds. Random seed 42 is used everywhere, so results are the same every run.

## Where each result lives
| Report section | In `late_delivery.py` |
| --- | --- |
| Data / split row counts | Sections 1–3 (printed "Rows", "Train / Validation / Test") |
| Model A: logistic regression | Section 4 |
| Model B: random forest | Section 5 |
| Comparison at default cutoff | Section 6 |
| Adjusted cutoffs (final comparison) | Section 7 |
| AI prompts | `ai/prompts/` |
