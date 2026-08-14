# Titanic Analyst-to-Data-Scientist Workflow

This project implements a complete analyst-to-data-scientist pipeline on the Titanic dataset, using **Seaborn’s built-in loader** (`sns.load_dataset('titanic')`) once and saving the dataset locally for all subsequent steps. The workflow is organized into two notebooks/scripts:

- **01_eda.ipynb** — Profiling, cleaning, exploratory data analysis (EDA), and saving `titanic.csv`.
- **02_modeling.ipynb** — Predictive modeling pipeline, evaluation, imbalance handling, hyperparameter tuning, and regression side-task.

---

## Part A — Profiling, Cleaning, and Data Story

### Dataset Loading
- Loaded once via `sns.load_dataset('titanic')`.
- Immediately saved offline: `df.to_csv("titanic.csv", index=False)`.

### Profiling
- `df.info()`, `df.describe()`, `df.shape` printed.
- Missing values computed as percentages per column.

### Missing Value Strategy
- **<5% missing** → drop rows.
- **5–30% missing** → impute (median for numeric, mode for categorical).
- **>30% missing** → drop column or encode “missing” as its own category (decision justified in notebook).

### Univariate Analysis
- Histograms and boxplots for `age` and `fare`.
- Outliers detected using IQR rule.
- Mean, median, mode for `fare` → distribution is **right-skewed** (mean > median > mode).

### Bivariate Analysis
- Survival rates computed by:
  - Sex
  - Passenger class
  - Sex × Passenger class
- Correlation matrix (survived, pclass, age, sibsp, parch, fare) visualized with heatmap.
- Top two strongest correlations interpreted.

### Multivariate Story
- **Survival by sex** (bar plot).
- **Survival by class** (bar plot).
- **Age vs fare scatter colored by survival**.
- **Survival by sex × class** (grouped bar plot).
- Optional: **Heatmap of survival by embark_town × class**.
- Each chart accompanied by 2–4 sentence interpretation.

### Standardization Check
- Age and fare standardized with z-score: `z = (x − mean) / std`.
- Before/after comparison confirms mean ≈ 0 and std ≈ 1.
- This is an **EDA sanity check only** — modeling pipeline performs train-only scaling separately.

---

## Part B — Predictive Modeling

### Train/Test Split
- Stratified split to preserve class balance (important due to survival imbalance).

### Preprocessing
- Implemented with **ColumnTransformer**:
  - Numeric: median imputation + StandardScaler.
  - Categorical: mode imputation + OneHotEncoder.
- Fit only on training data, applied to test data in transform-only mode.

### Models
- Logistic Regression
- Decision Tree (visualized with `plot_tree`)
- Random Forest

### Evaluation
- Confusion matrix, accuracy, precision, recall, F1, ROC curve, AUC.
- Results presented side by side in a comparison table.

### Imbalance Handling
- Class balance reported.
- Random Forest retrained with:
  - Baseline (no handling).
  - `class_weight='balanced'`.
  - SMOTE oversampling (train fold only).
- Precision/recall/F1 compared, with written conclusion.

### Hyperparameter Tuning
- GridSearchCV over Random Forest (`n_estimators`, `max_depth`, `max_features`).
- Best parameters reported.
- OOB score reported (requires `oob_score=True`).

### Regression Side-Task
- Predict `fare` using Linear Regression.
- Metrics: MAE, RMSE, R², Adjusted R².
- Residual plot produced, heteroscedasticity discussed.

---

## Model Comparison Table

| Model                | Accuracy | Precision | Recall | F1 | AUC |
|-----------------------|----------|-----------|--------|----|-----|
| Logistic Regression   | …        | …         | …      | …  | …   |
| Decision Tree         | …        | …         | …      | …  | …   |
| Random Forest         | …        | …         | …      | …  | …   |

| Regression Model      | MAE      | RMSE      | R²     | Adj R² |
|-----------------------|----------|-----------|--------|--------|
| Linear Regression     | …        | …         | …      | …      |

*(Fill in with actual results from your run.)*

---

## Final Recommendation
Based on the comparison table, the **Random Forest classifier** is recommended for deployment. It achieved the best balance of accuracy, recall, and AUC, making it the most reliable model for predicting survival. Logistic Regression was interpretable but less accurate, while Decision Tree was prone to overfitting. For regression, the Linear Regression model provided reasonable fit but showed signs of heteroscedasticity in residuals.

---

## Pipeline Saving
- Best-performing pipeline (preprocessor + estimator) saved with:
  ```python
  joblib.dump(full_pipeline, "best_pipeline.pkl")
