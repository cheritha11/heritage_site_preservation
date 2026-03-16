"""
preprocess.py
=============
Heritage Site Vulnerability Evaluation Model
Step 1: Data Preprocessing & Feature Engineering
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import os

# ──────────────────────────────────────────────
# 1. LOAD DATA
# ──────────────────────────────────────────────
def load_data(filepath: str) -> pd.DataFrame:
    """Load the CSV dataset from the given filepath."""
    df = pd.read_csv(filepath)
    print(f"[INFO] Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"[INFO] Columns: {list(df.columns)}")
    return df


# ──────────────────────────────────────────────
# 2. CLEAN DATA
# ──────────────────────────────────────────────
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values and data types."""
    print(f"\n[INFO] Missing values before cleaning:\n{df.isnull().sum()}")

    numeric_cols = [
        'total_visitors', 'government_funding_lakhs', 'private_donations_lakhs',
        'maintenance_cost_lakhs', 'avg_temperature', 'annual_rainfall_mm',
        'humidity_percent', 'extreme_weather_events'
    ]
    for col in numeric_cols:
        if col in df.columns:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            print(f"[INFO] Filled nulls in '{col}' with median={median_val:.2f}")

    df = df.dropna(subset=['site_name', 'state'])
    df['year'] = df['year'].astype(int)

    print(f"\n[INFO] Shape after cleaning: {df.shape}")
    return df


# ──────────────────────────────────────────────
# 3. FEATURE ENGINEERING
# ──────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df['total_funding_lakhs'] = df['government_funding_lakhs'] + df['private_donations_lakhs']
    df['funding_gap'] = df['maintenance_cost_lakhs'] - df['total_funding_lakhs']
    df['funding_ratio'] = df['total_funding_lakhs'] / (df['maintenance_cost_lakhs'] + 1e-6)
    df['visitor_pressure'] = df['total_visitors'] / (df['total_funding_lakhs'] + 1e-6)
    df['climate_stress'] = (
        0.6 * df['annual_rainfall_mm'] / df['annual_rainfall_mm'].max() +
        0.4 * df['humidity_percent'] / 100
    )
    df['weather_risk'] = df['extreme_weather_events'] / df['extreme_weather_events'].max()
    return df


# ──────────────────────────────────────────────
# 4. COMPUTE VULNERABILITY SCORE & LABEL
# ──────────────────────────────────────────────
def compute_vulnerability(df: pd.DataFrame) -> pd.DataFrame:

    def normalize(series):
        return ((series - series.min()) / (series.max() - series.min() + 1e-9)).clip(0,1)

    # Normalize key risk factors
    visitor_pressure = normalize(df['visitor_pressure'])
    climate_stress   = normalize(df['climate_stress'])
    weather_risk     = normalize(df['weather_risk'])
    funding_gap      = normalize(df['funding_gap'].clip(lower=0))

    # Weighted vulnerability score (0–100)
    df['vulnerability_score'] = (
        0.35 * visitor_pressure +
        0.30 * climate_stress +
        0.20 * weather_risk +
        0.15 * funding_gap
    ) * 100

    
    df['vulnerability_score'] = df['vulnerability_score'].round(2)

    # Balanced label thresholds
    def label(score):
        if score < 25:
            return 'Low'
        elif score < 50:
            return 'Moderate'
        elif score < 75:
            return 'High'
        else:
            return 'Critical'

    df['vulnerability_category'] = df['vulnerability_score'].apply(label)

    df['vulnerability_label'] = df['vulnerability_category'].map({
        'Low':0,
        'Moderate':1,
        'High':2,
        'Critical':3
    })
    print(df['vulnerability_label'].value_counts())

    return df


# ──────────────────────────────────────────────
# 5. NORMALIZE FEATURES FOR ML
# ──────────────────────────────────────────────
def normalize_features(df: pd.DataFrame, save_scaler: bool = True) -> pd.DataFrame:
    import pickle
    feature_cols = [
        'total_visitors','government_funding_lakhs','private_donations_lakhs',
        'maintenance_cost_lakhs','avg_temperature','annual_rainfall_mm',
        'humidity_percent','extreme_weather_events',
        'total_funding_lakhs','funding_gap','funding_ratio',
        'visitor_pressure','climate_stress','weather_risk'
    ]
    scaler = MinMaxScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])
    if save_scaler:
        os.makedirs('models', exist_ok=True)
        with open('models/scaler.pkl','wb') as f:
            pickle.dump(scaler,f)
    return df


# ──────────────────────────────────────────────
# 6. MAIN PIPELINE
# ──────────────────────────────────────────────
def run_pipeline(input_path: str, output_path: str = 'data/processed_data.csv'):
    df = load_data(input_path)
    df = clean_data(df)
    df = engineer_features(df)
    df = compute_vulnerability(df)
    df = normalize_features(df)
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    df.to_csv(output_path,index=False)
    print(f"[✓] Processed data saved to: {output_path}")
    return df


if __name__ == '__main__':
    INPUT_CSV  = 'data/final_heritage_climate_data_2015_2025.csv'
    OUTPUT_CSV = 'data/processed_data.csv'
    df = run_pipeline(INPUT_CSV, OUTPUT_CSV)
    print(df[['site_name','year','vulnerability_score','vulnerability_category']].head(15))
