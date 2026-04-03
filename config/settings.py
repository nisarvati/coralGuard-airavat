import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")


class Settings:
    DB_PATH = os.getenv("DB_PATH", "coralguard.db")
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
    ERDDAP_BASE = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/NOAA_DHW"
    LAT_MIN = 22.25
    LAT_MAX = 23.00
    LON_MIN = 69.00
    LON_MAX = 70.50
    HISTORY_START = "2022-01-01"
    HISTORY_END = "2025-12-31"


settings = Settings()