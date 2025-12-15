import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import pickle
data = pd.read_csv("employee_data.csv")
features = [
    'Age', 'DistanceFromHome', 'MonthlyIncome', 'NumCompaniesWorked',
    'PercentSalaryHike', 'TotalWorkingYears', 'YearsAtCompany',
    'YearsSinceLastPromotion', 'YearsWithCurrManager', 'BusinessTravel',
    'Department', 'Gender', 'JobRole', 'MaritalStatus', 'OverTime'
]
target = 'Attrition'
X = data[features]
y = data[target].apply(lambda x: 1 if x == 'Yes' else 0)  
numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
    ]
)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
models = {
    "RandomForest": {
        "model": RandomForestClassifier(random_state=42),
        "params": {
            "clf__n_estimators": [100, 200],
            "clf__max_depth": [5, 8, 10]
        }
    },
    "SVM": {
        "model": SVC(probability=True, random_state=42),
        "params": {
            "clf__C": [0.1, 1, 10],
            "clf__kernel": ['linear', 'rbf']
        }
    },
    "LogisticRegression": {
        "model": LogisticRegression(max_iter=1000, random_state=42),
        "params": {
            "clf__C": [0.01, 0.1, 1, 10]
        }
    }
}
for model_name, mp in models.items():
    print(f"\nTraining {model_name}...")
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('clf', mp['model'])
    ]) 
    grid = GridSearchCV(pipeline, mp['params'], cv=5, scoring='accuracy', n_jobs=-1)
    grid.fit(X_train, y_train)
    print(f"{model_name} Best Params: {grid.best_params_}")
    y_pred = grid.predict(X_test)
    y_prob = grid.predict_proba(X_test)[:, 1] if hasattr(grid.best_estimator_['clf'], "predict_proba") else np.zeros_like(y_pred)
    acc = accuracy_score(y_test, y_pred) * 100
    roc = roc_auc_score(y_test, y_prob) if y_prob.any() else 0.0
    print(f"{model_name} Results:")
    print(f"Accuracy: {acc:.2f} %")
    print(f"ROC AUC: {roc:.2f}")
    print(classification_report(y_test, y_pred))   
    filename = f"{model_name}_pipeline.pkl"
    with open(filename, 'wb') as f:
        pickle.dump(grid.best_estimator_, f)
    print(f"{model_name} model saved successfully.")
