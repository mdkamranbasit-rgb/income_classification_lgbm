# Income Classification (`<=50K` vs `>50K`) with LightGBM

## Problem Definition
Supervised binary classification predicting whether an individual's annual income exceeds **$50,000** using demographic, educational, financial, and employment attributes from the U.S. Census Bureau **Adult** dataset (`data.csv`, 32,561 records, 13 predictors, and 1 target column).

- **Class 0 (`<=50K`)**: Annual income `<= $50,000` (24,720 rows in the dataset; 4,945 in the 20% stratified test split).
- **Class 1 (`>50K`)**: Annual income `> $50,000` (1,568 in the 20% stratified test split).

## Economic & Modeling Context
Modeling income brackets helps analyze socio-economic drivers of earnings, inspect wage disparities across demographic segments, and inform policy or resource allocation. The pipeline uses **LightGBM** (`LGBMClassifier`) after imputing missing values (`Unknown` for categoricals) and applying `OneHotEncoder(min_frequency=0.03, drop='first')`, expanding the 13 raw columns to 42 encoded features.

## Model Results Summary

| Model Stage | Key Configuration | Test AUC (`y_pred`) | Accuracy | Class 1 Precision / Recall / F1 | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Baseline** | Default `LGBMClassifier` (5-fold CV ROC-AUC: `0.9260`) | 0.8042 | 0.88 | 0.78 / 0.67 / 0.72 | `[[4655, 290], [522, 1046]]` |
| **RandomizedSearchCV** | `max_depth=17`, `num_leaves=37`, `min_child_samples=114`, `colsample_bytree≈0.785`, `subsample≈0.714` | 0.8066 | 0.88 | 0.79 / 0.67 / 0.72 | `[[4663, 282], [517, 1051]]` |
| **GridSearchCV** | `max_depth=12`, `num_leaves=30`, `min_child_samples=100`, `colsample_bytree=0.6`, `subsample=0.6` | 0.8038 | 0.88 | 0.79 / 0.66 / 0.72 | `[[4667, 278], [527, 1041]]` |

## Notes & Caveats
- **Best test run**: `optimized_model` (`RandomizedSearchCV`) leads on test AUC (`0.8066`) and Class 1 recall (`0.67`, 1,051 TPs).
- **AUC metric caveat**: Passing hard predictions (`y_pred`) into `roc_auc_score` lowers test AUC to `~0.804–0.807` compared to probability-based 5-fold CV ROC-AUC (`0.9260`). Use `predict_proba(X_test)[:, 1]` for true ROC-AUC.
- **Leakage & feature check**: Fit `OneHotEncoder` inside the training fold/split only, and consider separating or dropping `fnlwgt` since it is a census sampling weight rather than an individual income trait.
- **Graphic cleanup**: Replace garbled placeholder text in section 5 of `image_39fabe.jpg` before reusing it in reports.

## Files
- `income_classification_lgbm.ipynb`: End-to-end preprocessing, CV, tuning, and evaluation notebook.
- `README.md`: Project overview, results table, and modeling notes.
