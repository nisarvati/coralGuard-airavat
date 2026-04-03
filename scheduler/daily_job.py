import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from apscheduler.schedulers.blocking import BlockingScheduler
from config.settings import settings


def run_daily_pipeline():
    print("Running daily pipeline...")
    from data_ingestion.noaa_fetcher import fetch_latest
    from models.feature_engine import compute_features
    from models.prophet_trainer import train_and_forecast
    from models.anomaly_scorer import score_anomalies
    from services.alert_pipeline import generate_alerts

    fetch_latest()
    compute_features()
    train_and_forecast()
    score_anomalies()
    generate_alerts()
    print("Daily pipeline complete.")


if __name__ == "__main__":
    scheduler = BlockingScheduler()
    scheduler.add_job(
        run_daily_pipeline,
        'cron',
        hour=settings.DAILY_FETCH_HOUR,
        minute=settings.DAILY_FETCH_MINUTE,
    )
    print(f"Scheduler started. Pipeline runs daily at {settings.DAILY_FETCH_HOUR}:{settings.DAILY_FETCH_MINUTE:02d}")
    print("Press Ctrl+C to stop.")
    scheduler.start()