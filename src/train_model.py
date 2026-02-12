from __future__ import annotations

import argparse
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train sign-language baseline classifier")
    parser.add_argument("--data", required=True, help="Path to landmarks CSV")
    parser.add_argument("--out", required=True, help="Path to save trained model (.joblib)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    df = pd.read_csv(args.data)
    if "label" not in df.columns:
        raise ValueError("CSV must contain a 'label' column")

    y = df["label"].astype(str)
    X = df.drop(columns=["label"]).to_numpy(dtype=np.float32)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print(classification_report(y_test, preds))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    joblib.dump(model, args.out)
    print(f"Saved model to: {args.out}")


if __name__ == "__main__":
    main()
