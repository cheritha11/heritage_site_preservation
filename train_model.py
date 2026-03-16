"""
train_model.py
==============
Heritage Site Vulnerability Evaluation Model
Step 2: ML Model Training, Evaluation & Saving
"""

import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import StandardScaler
from sklearn.utils.multiclass import unique_labels


# ──────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────

PROCESSED_CSV = 'data/processed_data.csv'
MODEL_DIR = 'models'
PLOTS_DIR = 'plots'

FEATURE_COLS = [
    'total_visitors',
    'government_funding_lakhs',
    'private_donations_lakhs',
    'maintenance_cost_lakhs',
    'avg_temperature',
    'annual_rainfall_mm',
    'humidity_percent',
    'extreme_weather_events',
    'total_funding_lakhs',
    'funding_gap',
    'funding_ratio',
    'visitor_pressure',
    'climate_stress',
    'weather_risk'
]

TARGET_COL = 'vulnerability_label'
LABEL_NAMES = ['Low', 'Moderate', 'High', 'Critical']


# ──────────────────────────────────────────────
# 1. LOAD DATA
# ──────────────────────────────────────────────

def load_data():
    df = pd.read_csv(PROCESSED_CSV)

    print(f"[INFO] Loaded dataset: {df.shape}")

    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    print("\n[INFO] Class distribution:")
    print(y.value_counts().sort_index())

    return X, y


# ──────────────────────────────────────────────
# 2. SCALE + SPLIT DATA
# ──────────────────────────────────────────────

def preprocess_data(X, y):

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print(f"\n[INFO] Train size: {len(X_train)}")
    print(f"[INFO] Test size : {len(X_test)}")

    return X_train, X_test, y_train, y_test, scaler


# ──────────────────────────────────────────────
# 3. TRAIN RANDOM FOREST
# ──────────────────────────────────────────────

def train_random_forest(X_train, y_train):

    print("\n[INFO] Training Random Forest...")

    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [None, 10, 20],
        'min_samples_split': [2, 5]
    }

    rf = RandomForestClassifier(
        random_state=42,
        n_jobs=-1,
        class_weight='balanced'
    )

    grid = GridSearchCV(
        rf,
        param_grid,
        cv=5,
        scoring='accuracy',
        n_jobs=-1
    )

    grid.fit(X_train, y_train)

    print("[INFO] Best RF Params:", grid.best_params_)
    print("[INFO] Best RF CV Accuracy:", grid.best_score_)

    return grid.best_estimator_


# ──────────────────────────────────────────────
# 4. TRAIN GRADIENT BOOSTING
# ──────────────────────────────────────────────

def train_gradient_boosting(X_train, y_train):

    print("\n[INFO] Training Gradient Boosting...")

    gb = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=4,
        subsample=0.8,
        random_state=42
    )

    gb.fit(X_train, y_train)

    scores = cross_val_score(gb, X_train, y_train, cv=5)

    print(f"[INFO] GB CV Accuracy: {scores.mean():.4f} ± {scores.std():.4f}")

    return gb


# ──────────────────────────────────────────────
# 5. EVALUATE MODEL
# ──────────────────────────────────────────────

def evaluate_model(model, X_test, y_test, model_name):

    os.makedirs(PLOTS_DIR, exist_ok=True)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)

    print("\n" + "="*40)
    print(model_name)
    print("="*40)

    print(f"Accuracy: {acc:.4f}")

    labels_present = unique_labels(y_test, y_pred)
    target_names = [LABEL_NAMES[i] for i in labels_present]

    print("\nClassification Report:\n")

    print(classification_report(
        y_test,
        y_pred,
        labels=labels_present,
        target_names=target_names
    ))

    cm = confusion_matrix(y_test, y_pred, labels=labels_present)

    fig, ax = plt.subplots(figsize=(6,5))

    disp = ConfusionMatrixDisplay(cm, display_labels=target_names)

    disp.plot(ax=ax, cmap='Blues', colorbar=False)

    plt.title(f"{model_name} Confusion Matrix")

    plt.tight_layout()

    file = f"{PLOTS_DIR}/confusion_{model_name.lower().replace(' ','_')}.png"

    plt.savefig(file)

    plt.close()

    print("[INFO] Saved:", file)

    return acc


# ──────────────────────────────────────────────
# 6. FEATURE IMPORTANCE
# ──────────────────────────────────────────────

def plot_feature_importance(model):

    os.makedirs(PLOTS_DIR, exist_ok=True)

    importances = model.feature_importances_

    idx = np.argsort(importances)[::-1]

    plt.figure(figsize=(9,5))

    plt.bar(range(len(importances)), importances[idx])

    plt.xticks(
        range(len(importances)),
        [FEATURE_COLS[i] for i in idx],
        rotation=40,
        ha="right"
    )

    plt.title("Feature Importance")

    plt.tight_layout()

    path = f"{PLOTS_DIR}/feature_importance.png"

    plt.savefig(path)

    plt.close()

    print("[INFO] Saved:", path)


# ──────────────────────────────────────────────
# 7. SAVE MODEL
# ──────────────────────────────────────────────

def save_model(model, scaler):

    os.makedirs(MODEL_DIR, exist_ok=True)

    with open(f"{MODEL_DIR}/best_model.pkl", "wb") as f:
        pickle.dump(model, f)

    with open(f"{MODEL_DIR}/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    print("[✓] Model + Scaler saved")


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────

if __name__ == "__main__":

    print("="*50)
    print("HERITAGE VULNERABILITY MODEL TRAINING")
    print("="*50)

    X, y = load_data()

    X_train, X_test, y_train, y_test, scaler = preprocess_data(X, y)

    rf_model = train_random_forest(X_train, y_train)

    gb_model = train_gradient_boosting(X_train, y_train)

    rf_acc = evaluate_model(rf_model, X_test, y_test, "Random Forest")

    gb_acc = evaluate_model(gb_model, X_test, y_test, "Gradient Boosting")

    best_model = rf_model if rf_acc >= gb_acc else gb_model

    print("\n[✓] Best Model:", "Random Forest" if rf_acc >= gb_acc else "Gradient Boosting")

    if hasattr(best_model, "feature_importances_"):
        plot_feature_importance(best_model)

    save_model(best_model, scaler)

    print("\nTraining Complete")