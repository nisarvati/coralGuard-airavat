import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import settings


def init_database():
    conn = sqlite3.connect(settings.DB_PATH)
    conn.executescript("""
    
    -- Raw satellite data per zone per day
    CREATE TABLE IF NOT EXISTS reef_observations (
        date TEXT NOT NULL,
        zone_id TEXT NOT NULL,
        zone_name TEXT NOT NULL,
        sst REAL,
        sst_anom REAL,
        hotspot REAL,
        dhw REAL,
        baa REAL,
        UNIQUE(date, zone_id)
    );

    -- Engineered features
    CREATE TABLE IF NOT EXISTS reef_features (
        date TEXT NOT NULL,
        zone_id TEXT NOT NULL,
        zone_name TEXT NOT NULL,
        sst REAL,
        sst_anom REAL,
        hotspot REAL,
        dhw REAL,
        baa REAL,
        sst_zscore REAL,
        sst_delta REAL,
        slope_7d REAL,
        slope_14d REAL,
        consec_anomalous_days INTEGER DEFAULT 0,
        sst_7d_mean REAL,
        UNIQUE(date, zone_id)
    );

    -- Prophet model outputs
    CREATE TABLE IF NOT EXISTS reef_prophet (
        date TEXT NOT NULL,
        zone_id TEXT NOT NULL,
        zone_name TEXT NOT NULL,
        sst REAL,
        sst_predicted REAL,
        sst_residual REAL,
        ci_lower REAL,
        ci_upper REAL,
        resid_zscore REAL,
        prophet_flag INTEGER DEFAULT 0,
        UNIQUE(date, zone_id)
    );

    -- Forward forecasts
    CREATE TABLE IF NOT EXISTS reef_forecast (
        generated_date TEXT NOT NULL,
        forecast_date TEXT NOT NULL,
        zone_id TEXT NOT NULL,
        zone_name TEXT NOT NULL,
        sst_predicted REAL,
        ci_lower REAL,
        ci_upper REAL,
        dhw_predicted REAL,
        bleaching_probability REAL,
        UNIQUE(generated_date, forecast_date, zone_id)
    );

    -- Scored anomalies with urgency
    CREATE TABLE IF NOT EXISTS reef_scored (
        date TEXT NOT NULL,
        zone_id TEXT NOT NULL,
        zone_name TEXT NOT NULL,
        sst REAL,
        sst_anom REAL,
        dhw REAL,
        baa REAL,
        urgency_score REAL,
        alert_level TEXT,
        signals_firing INTEGER DEFAULT 0,
        convergence_met INTEGER DEFAULT 0,
        consec_anomalous_days INTEGER DEFAULT 0,
        slope_7d REAL,
        resid_zscore REAL,
        sst_zscore REAL,
        sst_7d_mean REAL,
        sst_predicted REAL,
        monsoon_confidence REAL DEFAULT 1.0,
        UNIQUE(date, zone_id)
    );

    -- Alert action cards
    CREATE TABLE IF NOT EXISTS reef_alerts (
        date TEXT,
        zone_id TEXT,
        zone_name TEXT,
        alert_level TEXT,
        urgency_score REAL,
        sst REAL,
        sst_anomaly REAL,
        dhw REAL,
        signals_firing INTEGER,
        signals_detail TEXT,
        consec_anomalous_days INTEGER,
        recommended_action TEXT,
        projected_timeline TEXT,
        precursor_match_score REAL
    );

    """)
    conn.close()
    print("Database initialized: 6 tables created in", settings.DB_PATH)


if __name__ == "__main__":
    init_database()