# Cost-Sensitive Purchase Intent Modeling

Predicts purchase intent (Revenue) for e-commerce sessions and evaluates an intervention policy using an expected-value cost model.

## Problem (Decision Policy)
At the end of a session, before the user clicks YES/NO:
- If the model predicts **NO purchase**, trigger a chat intervention.
- Intervention cost: **$50**
- Intervention success rate on true non-buyers (NO -> YES): **20%**
- Profit per successful sale: **$1000**

## Approach
- Feature engineering: Total Pages, Total Duration (+ log transforms)
- Outlier removal: z-score on selected numeric features (after log1p)
- Encoding: one-hot for nominal categories; ordinal encoding for Month
- Models: KNN (+ PCA on numeric features), Random Forest, Decision Tree
- Evaluation: ROC-AUC, confusion matrix, TPR/FPR, and expected net benefit

## Data
The dataset is **not included**. Place it locally at:
`data/TEB_V2_FOR_ASSIGNMENT_NO_ERRORS_online_shoppers_intention.xlsx`

## Quickstart
```bash
pip install -r requirements.txt
python -m src.run_pipeline --model all