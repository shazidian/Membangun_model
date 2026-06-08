import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                              recall_score, roc_auc_score, confusion_matrix,
                              ConfusionMatrixDisplay, classification_report)
import dagshub
import json
import os

# dagshub.init(repo_owner='shazidian', repo_name='mlsystem-heart-disease', mlflow=True)
mlflow.set_tracking_uri("http://127.0.0.1:5000")

df = pd.read_csv('heart_disease_preprocessing.csv')
X = df.drop('target', axis=1)
y = df['target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

mlflow.set_experiment("Heart Disease - Hyperparameter Tuning")

# Grid Search
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 5, None],
    'min_samples_split': [2, 5]
}

base_model = RandomForestClassifier(random_state=42)
grid_search = GridSearchCV(base_model, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_
best_params = grid_search.best_params_

with mlflow.start_run(run_name="RandomForest-Tuned"):
    # Manual logging params
    for param, value in best_params.items():
        mlflow.log_param(param, value)
    
    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]
    
    # Manual logging metrics
    mlflow.log_metric("accuracy", accuracy_score(y_test, y_pred))
    mlflow.log_metric("f1_score", f1_score(y_test, y_pred))
    mlflow.log_metric("precision", precision_score(y_test, y_pred))
    mlflow.log_metric("recall", recall_score(y_test, y_pred))
    mlflow.log_metric("roc_auc", roc_auc_score(y_test, y_proba))
    
    # Artefak 1: Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm)
    disp.plot()
    plt.title("Confusion Matrix - Tuned Model")
    plt.savefig("confusion_matrix.png")
    mlflow.log_artifact("confusion_matrix.png")
    
    # Artefak 2: Classification Report
    report = classification_report(y_test, y_pred, output_dict=True)
    with open("classification_report.json", "w") as f:
        json.dump(report, f, indent=2)
    mlflow.log_artifact("classification_report.json")
    
    # Artefak 3: Feature Importance
    feat_imp = pd.DataFrame({
        'feature': X.columns,
        'importance': best_model.feature_importances_
    }).sort_values('importance', ascending=False)
    feat_imp.to_csv("feature_importance.csv", index=False)
    feat_imp.plot(kind='bar', x='feature', y='importance', figsize=(10,5))
    plt.title("Feature Importance")
    plt.tight_layout()
    plt.savefig("feature_importance.png")
    mlflow.log_artifact("feature_importance.csv")
    mlflow.log_artifact("feature_importance.png")
    
    # Log model
    mlflow.sklearn.log_model(best_model, "model")
    
    print(f"Best params: {best_params}")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")