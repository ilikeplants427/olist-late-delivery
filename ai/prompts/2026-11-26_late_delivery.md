# AI prompt log: late delivery model and report

Tool: Claude (Anthropic, Claude Opus 5.5), November 26, 2026

## Prompt 1
> Using this question: Late Delivery Prediction (classification, early-warning alert). "Predict whether an order will deliver late, from features available at order placement. Recommendation: which model to power an early-warning alert." ... Submit a three-page report comparing two predictive models on the same Olist business question and recommending one for deployment. [Required sections 1-9 listed.]

## Prompt 2
> change the code and models to be as simple and basic as possible, mimicking student written, but still runs correctly. choose models a student would pick

## Response (summary)
Claude wrote `late_delivery.py` (SQLite pull, 70/15/15 stratified split, logistic regression and random forest with class_weight="balanced", one hyperparameter tuned on validation, cutoff lowered to reach at least 70% validation recall) and drafted the report text from the script's printed output.

## How I checked and edited
- Ran the script and confirmed the row counts (67,529 / 14,470 / 14,471) and test metrics match the report.
- All numbers in the report come from the script output, not from AI-written text.
- [Add your own edits here.]
