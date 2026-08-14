import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve, mean_absolute_error,
                             mean_squared_error, r2_score)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE


# Load Titanic dataset once
df = sns.load_dataset("titanic")

# Save offline fallback
df.to_csv("titanic.csv", index=False)

# Profile
print(df.info())
print(df.describe())
print(df.shape)

# Missing values percentage
missing_pct = df.isnull().mean() * 100
print(missing_pct[missing_pct > 0])


# Histograms & boxplots
fig, axes = plt.subplots(2, 2, figsize=(12,8))
sns.histplot(df['age'].dropna(), kde=True, ax=axes[0,0])
sns.boxplot(x=df['age'], ax=axes[0,1])
sns.histplot(df['fare'].dropna(), kde=True, ax=axes[1,0])
sns.boxplot(x=df['fare'], ax=axes[1,1])
plt.show()

# Outliers using IQR
def count_outliers(series):
    Q1, Q3 = series.quantile([0.25, 0.75])
    IQR = Q3 - Q1
    lower, upper = Q1 - 1.5*IQR, Q3 + 1.5*IQR
    return ((series < lower) | (series > upper)).sum()

print("Age outliers:", count_outliers(df['age'].dropna()))
print("Fare outliers:", count_outliers(df['fare'].dropna()))

# Mean/median/mode for fare
print(df['fare'].mean(), df['fare'].median(), df['fare'].mode()[0])



# Survival rate by sex
print(df.groupby('sex')['survived'].mean())

# Survival rate by pclass
print(df.groupby('pclass')['survived'].mean())

# Survival rate by sex & pclass
print(df.groupby(['sex','pclass'])['survived'].mean())

# Correlation matrix
num_cols = ['survived','pclass','age','sibsp','parch','fare']
corr = df[num_cols].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.show()

# Load cleaned Titanic dataset (from your committed CSV)
df = pd.read_csv("titanic.csv")

# --- Chart 1: Survival by Sex ---
plt.figure(figsize=(6,4))
sns.barplot(x="sex", y="survived", data=df, ci=None)
plt.title("Survival Rate by Sex")
plt.show()
# Interpretation: Women had a significantly higher survival rate than men.

# --- Chart 2: Survival by Passenger Class ---
plt.figure(figsize=(6,4))
sns.barplot(x="pclass", y="survived", data=df, ci=None)
plt.title("Survival Rate by Passenger Class")
plt.show()
# Interpretation: Passengers in 1st class had the highest survival rate, while 3rd class had the lowest.

# --- Chart 3: Age vs Fare Scatter, colored by Survival ---
plt.figure(figsize=(8,6))
sns.scatterplot(x="age", y="fare", hue="survived", data=df, alpha=0.6)
plt.title("Age vs Fare, Colored by Survival")
plt.show()
# Interpretation: Higher fares (wealthier passengers) were associated with higher survival, especially among younger passengers.

# --- Chart 4: Survival by Sex and Class (Grouped Bar Plot) ---
plt.figure(figsize=(8,6))
sns.barplot(x="pclass", y="survived", hue="sex", data=df, ci=None)
plt.title("Survival Rate by Sex and Class")
plt.show()
# Interpretation: Women in 1st and 2nd class had the highest survival rates, while men in 3rd class had the lowest.

# --- Chart 5 (optional extra): Heatmap of survival by embark_town and class ---
pivot = df.pivot_table(values="survived", index="embark_town", columns="pclass", aggfunc="mean")
plt.figure(figsize=(6,4))
sns.heatmap(pivot, annot=True, cmap="Blues", fmt=".2f")
plt.title("Survival Rate by Embark Town and Class")
plt.show()
# Interpretation: Survival varied by embarkation port, with 1st class passengers from Cherbourg showing especially high survival.




scaler = StandardScaler()
df[['age_z','fare_z']] = scaler.fit_transform(df[['age','fare']])

print(df[['age','age_z']].describe())
print(df[['fare','fare_z']].describe())





# Load cleaned Titanic dataset (from your committed CSV)
df = pd.read_csv("titanic.csv")

# --- Standardize age and fare ---
scaler = StandardScaler()
df[['age_z', 'fare_z']] = scaler.fit_transform(df[['age','fare']])

# Before/after comparison
print("Before standardization:")
print(df[['age','fare']].describe())

print("\nAfter standardization:")
print(df[['age_z','fare_z']].describe())

# Overlay distributions
fig, axes = plt.subplots(1,2, figsize=(12,5))
sns.histplot(df['age'].dropna(), kde=True, ax=axes[0], color="blue", label="Original")
sns.histplot(df['age_z'].dropna(), kde=True, ax=axes[0], color="red", label="Z-score")
axes[0].legend()
axes[0].set_title("Age Distribution Before/After Standardization")

sns.histplot(df['fare'].dropna(), kde=True, ax=axes[1], color="blue", label="Original")
sns.histplot(df['fare_z'].dropna(), kde=True, ax=axes[1], color="red", label="Z-score")
axes[1].legend()
axes[1].set_title("Fare Distribution Before/After Standardization")

plt.show()



# --- Target and features ---
X = df[['pclass','sex','age','sibsp','parch','fare','embarked']]
y = df['survived']

# --- Stratified split (important due to class imbalance) ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# --- Preprocessing ---
numeric_features = ['age','sibsp','parch','fare']
categorical_features = ['sex','embarked']

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ]
)

# --- Models ---
log_reg = Pipeline(steps=[('preprocessor', preprocessor),
                          ('classifier', LogisticRegression(max_iter=1000))])

dt = Pipeline(steps=[('preprocessor', preprocessor),
                     ('classifier', DecisionTreeClassifier(random_state=42))])

rf = Pipeline(steps=[('preprocessor', preprocessor),
                     ('classifier', RandomForestClassifier(random_state=42))])

# --- Train models ---
log_reg.fit(X_train, y_train)
dt.fit(X_train, y_train)
rf.fit(X_train, y_train)

# --- Evaluate ---
def evaluate_model(model, X_test, y_test, name):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:,1]
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "AUC": roc_auc_score(y_test, y_prob)
    }

results = []
for m, name in [(log_reg,"Logistic Regression"), (dt,"Decision Tree"), (rf,"Random Forest")]:
    results.append(evaluate_model(m, X_test, y_test, name))

results_df = pd.DataFrame(results)
print(results_df)

# --- Plot Decision Tree ---
plt.figure(figsize=(12,8))
plot_tree(dt.named_steps['classifier'], feature_names=dt.named_steps['preprocessor'].get_feature_names_out(), class_names=["Not Survived","Survived"], filled=True)
plt.show()

# --- Imbalance handling ---
print("Class balance:", y.value_counts(normalize=True))

rf_baseline = RandomForestClassifier(random_state=42)
rf_balanced = RandomForestClassifier(class_weight='balanced', random_state=42)

smote = SMOTE(random_state=42)

rf_smote = RandomForestClassifier(random_state=42)

# Fit pipelines
rf_baseline_pipe = Pipeline([('preprocessor', preprocessor), ('classifier', rf_baseline)])
rf_balanced_pipe = Pipeline([('preprocessor', preprocessor), ('classifier', rf_balanced)])

# Fix: Use imblearn.pipeline.Pipeline for SMOTE to apply preprocessing before sampling
rf_smote_pipe = ImbPipeline([('preprocessor', preprocessor),
                             ('sampler', smote),
                             ('classifier', rf_smote)])

rf_baseline_pipe.fit(X_train, y_train)
rf_balanced_pipe.fit(X_train, y_train)
# Fit rf_smote_pipe on original X_train, y_train; the pipeline handles preprocessing and SMOTE internally
rf_smote_pipe.fit(X_train, y_train)

for m,name in [(rf_baseline_pipe,"Baseline"),(rf_balanced_pipe,"Balanced"),(rf_smote_pipe,"SMOTE")]:
    y_pred = m.predict(X_test)
    print(name, "Precision:", precision_score(y_test,y_pred),
          "Recall:", recall_score(y_test,y_pred),
          "F1:", f1_score(y_test,y_pred))

# --- Hyperparameter tuning ---
from sklearn.model_selection import GridSearchCV

param_grid = {
    'classifier__n_estimators':[100,200],
    'classifier__max_depth':[None,5,10],
    'classifier__max_features':['sqrt','log2']
}

rf_tune = Pipeline([('preprocessor', preprocessor),
                    ('classifier', RandomForestClassifier(oob_score=True, random_state=42))])

grid = GridSearchCV(rf_tune, param_grid, cv=3, scoring='f1')
grid.fit(X_train, y_train)

print("Best params:", grid.best_params_)
print("Best OOB score:", grid.best_estimator_.named_steps['classifier'].oob_score_)

# --- Regression side-task: predict fare ---
X_reg = df[['pclass','sex','age','sibsp','parch','embarked']]
y_reg = df['fare']

# Preprocess
reg_preprocessor = ColumnTransformer([
    ('num', numeric_transformer, ['age','sibsp','parch']),
    ('cat', categorical_transformer, ['sex','embarked','pclass'])
])

reg_pipe = Pipeline([('preprocessor', reg_preprocessor),
                     ('regressor', LinearRegression())])

X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

reg_pipe.fit(X_train_r, y_train_r)
y_pred_r = reg_pipe.predict(X_test_r)

mae = mean_absolute_error(y_test_r, y_pred_r)
rmse = np.sqrt(mean_squared_error(y_test_r, y_pred_r))
r2 = r2_score(y_test_r, y_pred_r)
adj_r2 = 1 - (1-r2)*(len(y_test_r)-1)/(len(y_test_r)-X_test_r.shape[1]-1)

print("Regression metrics: MAE", mae, "RMSE", rmse, "R2", r2, "Adj R2", adj_r2)

# Residual plot
residuals = y_test_r - y_pred_r
plt.scatter(y_pred_r, residuals)
plt.axhline(0, color='red')
plt.xlabel("Predicted Fare")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.show()

# --- Save best pipeline ---
joblib.dump(rf, "best_pipeline.pkl")

# Reload and test
loaded = joblib.load("best_pipeline.pkl")
print("Reloaded pipeline prediction:", loaded.predict(X_test[:5]))




