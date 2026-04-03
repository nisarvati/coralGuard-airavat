ZONES = [
    {"zone_id": "pirotan",   "zone_name": "Pirotan Island",   "lat": 22.60, "lon": 69.93},
    {"zone_id": "narara",    "zone_name": "Narara Reef",       "lat": 22.58, "lon": 69.88},
    {"zone_id": "positra",   "zone_name": "Positra",           "lat": 22.55, "lon": 69.72},
    {"zone_id": "karambhar", "zone_name": "Karambhar Island",  "lat": 22.52, "lon": 69.80},
    {"zone_id": "ajad",      "zone_name": "Ajad Island",       "lat": 22.47, "lon": 70.12},
    {"zone_id": "bhaidar",   "zone_name": "Bhaidar Island",    "lat": 22.44, "lon": 70.05},
]

MONSOON_MONTHS = [6, 7, 8, 9]
DHW_BLEACH = 4.0
DHW_MORTALITY = 8.0
ZSCORE_THRESHOLD = 1.5
ZSCORE_SEVERE = 2.0
PROPHET_RESIDUAL_THRESHOLD = 2.0

URGENCY_WEIGHTS = {
    "zscore": 0.25, "prophet": 0.25, "persistence": 0.20,
    "acceleration": 0.15, "dhw": 0.15,
}

ALERT_SUPPRESSION_DAYS = 7
ALERT_MIN_URGENCY = 0.45
ALERT_MIN_SIGNALS = 2