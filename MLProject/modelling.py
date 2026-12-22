"""Training untuk MLflow Project (dipanggil oleh `mlflow run`)."""
import argparse
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", default="bank_preprocessing")
ap.add_argument("--n_estimators", type=int, default=200)
ap.add_argument("--max_depth", type=int, default=20)
ap.add_argument("--min_samples_leaf", type=int, default=5)
args = ap.parse_args()

data = Path(args.data_dir)
train, test = pd.read_csv(data / "train.csv"), pd.read_csv(data / "test.csv")
X_train, y_train = train.drop(columns="y"), train["y"]
X_test, y_test = test.drop(columns="y"), test["y"]

mlflow.sklearn.autolog(log_models=False)
with mlflow.start_run():
    model = RandomForestClassifier(
        n_estimators=args.n_estimators, max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        class_weight="balanced", random_state=42, n_jobs=-1,
    ).fit(X_train, y_train)
    pred, proba = model.predict(X_test), model.predict_proba(X_test)[:, 1]
    mlflow.log_metric("test_accuracy", accuracy_score(y_test, pred))
    mlflow.log_metric("test_f1", f1_score(y_test, pred))
    mlflow.log_metric("test_roc_auc", roc_auc_score(y_test, proba))
    mlflow.sklearn.log_model(
        model, "model",
        signature=infer_signature(X_train, model.predict(X_train)),
        input_example=X_train.head(5),
    )
