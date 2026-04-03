import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.feature_engine import compute_features
from models.prophet_trainer import train_and_forecast
from models.anomaly_scorer import score_anomalies
from services.alert_pipeline import generate_alerts
from models.precursor_matcher import match_precursors
from models.fishing_detector import detect_illegal_fishing

print("=" * 60)
print("CoralGuard — Full Pipeline Run")
print("=" * 60)

print("\n[1/7] Fetching latest NOAA data...")
try:
    from data_ingestion.noaa_fetcher import fetch_latest
    fetch_latest()
except Exception as e:
    print(f"  NOAA unavailable: {e}")
    print("  Continuing with existing data...")

print("\n[2/7] Computing features...")
compute_features()

print("\n[3/7] Training Prophet + forecasting...")
train_and_forecast()

print("\n[4/7] Scoring anomalies...")
score_anomalies()

print("\n[5/7] Generating alerts...")
generate_alerts()

print("\n[6/7] Precursor pattern matching...")
match_precursors()

print("\n[7/7] Illegal fishing detection...")
detect_illegal_fishing()

print("\n" + "=" * 60)
print("Pipeline complete. All tables updated.")
print("=" * 60)