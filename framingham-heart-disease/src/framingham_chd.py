"""
Framingham Heart Study - 10-year CHD risk prediction with logistic regression.

A command-line version of the analysis in framingham_heart_disease.ipynb:
loads the data, cleans it, runs a short EDA, trains and tests a logistic
regression model, and saves the figures to figures/.

Run from the repository root:
    python src/framingham_chd.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, accuracy_score,
                             precision_score, recall_score, f1_score)

RANDOM_STATE = 42
DATA = Path("data/framingham.csv")
FIG_DIR = Path("figures")


def load_and_clean() -> pd.DataFrame:
    """Load the dataset and impute missing values (median / mode)."""
    df = pd.read_csv(DATA)
    print(f"Loaded {df.shape[0]} patients, {df.shape[1]} columns "
          f"(CHD rate {df['TenYearCHD'].mean():.1%})")

    df["education"] = df["education"].fillna(df["education"].mode()[0])
    for col in ["cigsPerDay", "BPMeds", "totChol", "BMI", "heartRate", "glucose"]:
        df[col] = df[col].fillna(df[col].median())
    assert df.isna().sum().sum() == 0, "missing values remain after cleaning"
    return df


def make_model(class_weight=None) -> Pipeline:
    """Standardise features, then fit a logistic regression."""
    return Pipeline([
        ("scale", StandardScaler()),
        ("logreg", LogisticRegression(max_iter=1000, class_weight=class_weight,
                                      random_state=RANDOM_STATE)),
    ])


def evaluate(model, X_test, y_test, name) -> dict:
    proba = model.predict_proba(X_test)[:, 1]
    pred = model.predict(X_test)
    return {
        "model": name,
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, proba),
    }


def main() -> None:
    sns.set_theme(style="whitegrid")
    FIG_DIR.mkdir(exist_ok=True)

    df = load_and_clean()
    X = df.drop(columns="TenYearCHD")
    y = df["TenYearCHD"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)

    plain = make_model().fit(X_train, y_train)
    balanced = make_model(class_weight="balanced").fit(X_train, y_train)

    results = pd.DataFrame([
        evaluate(plain, X_test, y_test, "Logistic (plain)"),
        evaluate(balanced, X_test, y_test, "Logistic (balanced)"),
    ]).set_index("model")
    print("\nTest-set performance:")
    print(results.round(3))

    print("\nClassification report - balanced model:\n")
    print(classification_report(y_test, balanced.predict(X_test),
                                target_names=["No CHD", "CHD"]))

    # Confusion matrix + ROC
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    cm = confusion_matrix(y_test, balanced.predict(X_test))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["No CHD", "CHD"], yticklabels=["No CHD", "CHD"], ax=axes[0])
    axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("Actual")
    axes[0].set_title("Confusion matrix (balanced model)")
    for model, name, c in [(plain, "Plain", "#9ecae1"), (balanced, "Balanced", "#e45756")]:
        proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        axes[1].plot(fpr, tpr, color=c, lw=2,
                     label=f"{name} (AUC = {roc_auc_score(y_test, proba):.3f})")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
    axes[1].set_xlabel("False positive rate"); axes[1].set_ylabel("True positive rate")
    axes[1].set_title("ROC curve"); axes[1].legend(loc="lower right")
    plt.tight_layout(); plt.savefig(FIG_DIR / "04_confusion_roc.png", bbox_inches="tight")

    # Coefficients
    coefs = balanced.named_steps["logreg"].coef_[0]
    odds = pd.DataFrame({"feature": X.columns, "coefficient": coefs,
                         "odds_ratio": np.exp(coefs)}).sort_values("coefficient", key=abs,
                                                                   ascending=False)
    print("\nStrongest predictors (standardised coefficients):")
    print(odds.round(3).to_string(index=False))

    print("\nDone. Figures saved to figures/.")


if __name__ == "__main__":
    main()
