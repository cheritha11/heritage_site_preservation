"""
main.py
=======
Heritage Site Vulnerability Evaluation Model
Step 3: FastAPI Backend

How to run:
    pip install fastapi uvicorn scikit-learn pandas numpy
    uvicorn main:app --reload --port 8000

API docs (auto-generated):
    http://localhost:8000/docs

Endpoints:
    GET  /                      → health check
    GET  /sites                 → all sites with vulnerability scores
    GET  /sites/{site_name}     → single site details
    POST /predict               → predict vulnerability for new/custom input
    GET  /summary               → dashboard summary stats
    GET  /sites/filter/{cat}    → filter by category (Low/Moderate/High/Critical)
"""

import os
import pickle
import pandas as pd
import numpy as np
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# ──────────────────────────────────────────────
# APP SETUP
# ──────────────────────────────────────────────
app = FastAPI(
    title="Heritage Site Vulnerability API",
    description="Multi-Factor Vulnerability Evaluation Model for Cultural Heritage Preservation",
    version="1.0.0"
)

# Allow frontend (HTML/JS) to call this API from any origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ──────────────────────────────────────────────
# LOAD MODEL & DATA ON STARTUP
# ──────────────────────────────────────────────
MODEL_PATH     = 'models/best_model.pkl'
SCALER_PATH    = 'models/scaler.pkl'
DATA_PATH      = 'data/processed_data.csv'
RAW_DATA_PATH  = 'data/final_heritage_climate_data_2015_2025.csv'

FEATURE_COLS = [
    'total_visitors', 'government_funding_lakhs', 'private_donations_lakhs',
    'maintenance_cost_lakhs', 'avg_temperature', 'annual_rainfall_mm',
    'humidity_percent', 'extreme_weather_events',
    'total_funding_lakhs', 'funding_gap', 'funding_ratio',
    'visitor_pressure', 'climate_stress', 'weather_risk'
]
LABEL_NAMES = ['Low', 'Moderate', 'High', 'Critical']


def load_artifacts():
    """Load model, scaler, and dataset at startup."""
    model, scaler, df_processed, df_raw = None, None, None, None

    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        print("[✓] Model loaded")
    else:
        print(f"[WARN] Model not found at {MODEL_PATH}. Run train_model.py first.")

    if os.path.exists(SCALER_PATH):
        with open(SCALER_PATH, 'rb') as f:
            scaler = pickle.load(f)
        print("[✓] Scaler loaded")

    if os.path.exists(DATA_PATH):
        df_processed = pd.read_csv(DATA_PATH)
        print(f"[✓] Processed data loaded: {df_processed.shape}")
    elif os.path.exists(RAW_DATA_PATH):
        df_processed = pd.read_csv(RAW_DATA_PATH)
        df_processed = compute_vulnerability_fallback(df_processed)
        print(f"[✓] Raw data loaded and scored: {df_processed.shape}")

    return model, scaler, df_processed


def compute_vulnerability_fallback(df: pd.DataFrame) -> pd.DataFrame:
    """Compute vulnerability score without a trained model (rule-based fallback)."""
    df = df.copy()
    df['total_funding_lakhs'] = df['government_funding_lakhs'] + df['private_donations_lakhs']
    df['funding_gap'] = df['maintenance_cost_lakhs'] - df['total_funding_lakhs']

    def norm(s): return (s - s.min()) / (s.max() - s.min() + 1e-9)

    df['vulnerability_score'] = (
        norm(df['total_visitors']) * 30 +
        norm(df['extreme_weather_events']) * 25 +
        norm(df['annual_rainfall_mm']) * 20 +
        norm(df['humidity_percent']) * 10 +
        norm(df['funding_gap'].clip(lower=0)) * 15
    ).round(2)

    def label(s):
        if s < 30:   return 'Low'
        elif s < 55: return 'Moderate'
        elif s < 75: return 'High'
        else:        return 'Critical'

    df['vulnerability_category'] = df['vulnerability_score'].apply(label)
    return df


model, scaler, df_data = load_artifacts()


# ──────────────────────────────────────────────
# PYDANTIC SCHEMAS
# ──────────────────────────────────────────────
class SitePredictRequest(BaseModel):
    site_name: str = Field(default="Custom Site", description="Name of the heritage site")
    state: str = Field(default="Unknown", description="State/region")
    total_visitors: float = Field(..., description="Annual total visitors", example=500000)
    government_funding_lakhs: float = Field(..., description="Govt funding in lakhs INR", example=300.0)
    private_donations_lakhs: float = Field(..., description="Private donations in lakhs INR", example=80.0)
    maintenance_cost_lakhs: float = Field(..., description="Annual maintenance cost in lakhs INR", example=250.0)
    avg_temperature: float = Field(..., description="Average annual temperature °C", example=30.0)
    annual_rainfall_mm: float = Field(..., description="Annual rainfall in mm", example=1200.0)
    humidity_percent: float = Field(..., description="Average humidity percentage", example=65.0)
    extreme_weather_events: float = Field(..., description="Number of extreme weather events per year", example=3.0)


class VulnerabilityResponse(BaseModel):
    site_name: str
    state: str
    vulnerability_category: str
    confidence: float
    probabilities: dict
    score_breakdown: dict


# ──────────────────────────────────────────────
# HELPER: ENGINEER FEATURES FOR PREDICTION
# ──────────────────────────────────────────────
def prepare_input(data: dict) -> pd.DataFrame:
    total_funding    = data['government_funding_lakhs'] + data['private_donations_lakhs']
    funding_gap      = data['maintenance_cost_lakhs'] - total_funding
    funding_ratio    = total_funding / (data['maintenance_cost_lakhs'] + 1e-6)
    visitor_pressure = data['total_visitors'] / (total_funding + 1e-6)
    climate_stress   = (
        0.6 * data['annual_rainfall_mm'] / 3297.0 +
        0.4 * data['humidity_percent'] / 100.0
    )
    weather_risk = data['extreme_weather_events'] / 9.0

    full = {**data, 'total_funding_lakhs': total_funding, 'funding_gap': funding_gap,
            'funding_ratio': funding_ratio, 'visitor_pressure': visitor_pressure,
            'climate_stress': climate_stress, 'weather_risk': weather_risk}

    return pd.DataFrame([full])[FEATURE_COLS]


# ──────────────────────────────────────────────
# ENDPOINTS
# ──────────────────────────────────────────────

@app.get("/", tags=["Health"])
def root():
    return {
        "message": "Heritage Vulnerability API is running",
        "version": "1.0.0",
        "model_loaded": model is not None,
        "data_loaded": df_data is not None
    }


@app.get("/sites", tags=["Sites"])
def get_all_sites(year: Optional[int] = None):
    """
    Return aggregated vulnerability for all 42 heritage sites.
    Optional: filter by year (2015–2025).
    """
    if df_data is None:
        raise HTTPException(status_code=503, detail="Dataset not loaded. Check data path.")

    df = df_data.copy()
    if year:
        df = df[df['year'] == year]
        if df.empty:
            raise HTTPException(status_code=404, detail=f"No data found for year {year}")

    # Aggregate by site (mean across years)
    agg_cols = [
        'total_visitors', 'government_funding_lakhs', 'private_donations_lakhs',
        'maintenance_cost_lakhs', 'annual_rainfall_mm', 'humidity_percent',
        'extreme_weather_events', 'avg_temperature', 'vulnerability_score'
    ]
    available = [c for c in agg_cols if c in df.columns]
    grp = df.groupby(['site_name', 'state'])[available].mean().reset_index()

    def cat(s):
        if s < 30: return 'Low'
        elif s < 55: return 'Moderate'
        elif s < 75: return 'High'
        return 'Critical'

    if 'vulnerability_score' in grp.columns:
        grp['vulnerability_category'] = grp['vulnerability_score'].apply(cat)

    return grp.round(2).to_dict(orient='records')


@app.get("/sites/filter/{category}", tags=["Sites"])
def get_sites_by_category(category: str):
    """Return sites filtered by vulnerability category."""
    valid = ['Low', 'Moderate', 'High', 'Critical']
    if category not in valid:
        raise HTTPException(status_code=400, detail=f"Category must be one of {valid}")

    if df_data is None or 'vulnerability_category' not in df_data.columns:
        raise HTTPException(status_code=503, detail="Data not available")

    df = df_data[df_data['vulnerability_category'] == category]
    sites = df.groupby('site_name')['vulnerability_score'].mean().reset_index()
    sites['vulnerability_category'] = category
    return sites.round(2).to_dict(orient='records')


@app.get("/sites/{site_name}", tags=["Sites"])
def get_site_detail(site_name: str):
    """Return year-by-year data for a specific heritage site."""
    if df_data is None:
        raise HTTPException(status_code=503, detail="Dataset not loaded")

    df = df_data[df_data['site_name'].str.lower() == site_name.lower()]
    if df.empty:
        raise HTTPException(status_code=404, detail=f"Site '{site_name}' not found")

    return {
        "site_name": df.iloc[0]['site_name'],
        "state": df.iloc[0]['state'],
        "records": df.round(2).to_dict(orient='records')
    }


@app.post("/predict", response_model=VulnerabilityResponse, tags=["Prediction"])
def predict_vulnerability(request: SitePredictRequest):
    """
    Predict vulnerability category for a heritage site given its features.
    Uses the trained ML model (falls back to rule-based scoring if model unavailable).
    """
    data = request.dict()

    # Compute score breakdown (for UI transparency)
    total_funding = data['government_funding_lakhs'] + data['private_donations_lakhs']
    funding_gap   = max(0, data['maintenance_cost_lakhs'] - total_funding)

    score_breakdown = {
        "visitor_pressure_score": round(min(data['total_visitors'] / 9874647, 1) * 30, 2),
        "weather_risk_score":     round(min(data['extreme_weather_events'] / 9, 1) * 25, 2),
        "rainfall_score":         round(min(data['annual_rainfall_mm'] / 3297, 1) * 20, 2),
        "humidity_score":         round(min(data['humidity_percent'] / 100, 1) * 10, 2),
        "funding_gap_score":      round(min(funding_gap / 300, 1) * 15, 2),
    }
    total_score = round(sum(score_breakdown.values()), 2)

    def rule_based_category(score):
        if score < 30:   return 'Low'
        elif score < 55: return 'Moderate'
        elif score < 75: return 'High'
        return 'Critical'

    if model and scaler:
        try:
            row = prepare_input(data)
            row_scaled = scaler.transform(row)
            label_idx = int(model.predict(row_scaled)[0])
            proba = model.predict_proba(row_scaled)[0]
            category = LABEL_NAMES[label_idx]
            confidence = round(float(proba[label_idx]) * 100, 1)
            probabilities = {LABEL_NAMES[i]: round(float(p)*100, 1) for i, p in enumerate(proba)}
        except Exception as e:
            # Fallback to rule-based
            category = rule_based_category(total_score)
            confidence = 85.0
            probabilities = {c: 0.0 for c in LABEL_NAMES}
            probabilities[category] = confidence
    else:
        # No model loaded — use rule-based scoring
        category = rule_based_category(total_score)
        confidence = 85.0
        probabilities = {c: 0.0 for c in LABEL_NAMES}
        probabilities[category] = confidence

    return VulnerabilityResponse(
        site_name=data['site_name'],
        state=data['state'],
        vulnerability_category=category,
        confidence=confidence,
        probabilities=probabilities,
        score_breakdown=score_breakdown
    )


@app.get("/summary", tags=["Dashboard"])
def get_summary():
    """Return high-level dashboard statistics."""
    if df_data is None:
        raise HTTPException(status_code=503, detail="Dataset not loaded")

    df = df_data.copy()

    if 'vulnerability_category' not in df.columns:
        raise HTTPException(status_code=503, detail="Vulnerability scores not computed. Run preprocess.py first.")

    site_scores = df.groupby('site_name')['vulnerability_score'].mean()
    cat_counts  = df.groupby('site_name')['vulnerability_category'].last().value_counts().to_dict()

    return {
        "total_sites": int(df['site_name'].nunique()),
        "years_covered": sorted(df['year'].unique().tolist()),
        "category_distribution": cat_counts,
        "avg_vulnerability_score": round(float(site_scores.mean()), 2),
        "most_vulnerable_site": str(site_scores.idxmax()),
        "least_vulnerable_site": str(site_scores.idxmin()),
        "avg_visitors": round(float(df['total_visitors'].mean()), 0),
        "avg_rainfall_mm": round(float(df['annual_rainfall_mm'].mean()), 1),
        "avg_extreme_events": round(float(df['extreme_weather_events'].mean()), 2)
    }


@app.get("/years", tags=["Dashboard"])
def get_year_trend():
    """Return year-wise average vulnerability score trend."""
    if df_data is None:
        raise HTTPException(status_code=503, detail="Dataset not loaded")

    df = df_data.copy()
    if 'vulnerability_score' not in df.columns:
        raise HTTPException(status_code=503, detail="Scores not available")

    trend = df.groupby('year').agg(
        avg_score=('vulnerability_score', 'mean'),
        avg_visitors=('total_visitors', 'mean'),
        avg_rainfall=('annual_rainfall_mm', 'mean'),
        avg_events=('extreme_weather_events', 'mean')
    ).reset_index().round(2)

    return trend.to_dict(orient='records')
