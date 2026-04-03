import pandas as pd
import numpy as np
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import settings
from config.zones import ZONES

# Since VIIRS and Global Fishing Watch require authentication and large downloads,
# we simulate realistic vessel detection data for the hackathon demo.
# In production, this would pull from:
#   - VIIRS nighttime lights: https://www.ngdc.noaa.gov/eog/viirs/
#   - Global Fishing Watch AIS: https://globalfishingwatch.org/data-download/

# Marine National Park boundary (simplified polygon)
MNP_BOUNDARY = {
    "lat_min": 22.25, "lat_max": 22.70,
    "lon_min": 69.50, "lon_max": 70.20,
}


def generate_vessel_data(start_date="2025-01-01", end_date="2025-12-31"):
    """
    Simulate realistic vessel detection data.
    In production: replace with VIIRS + GFW API calls.
    
    Two data sources:
    1. AIS transponder data (legal vessels — visible on tracking)
    2. VIIRS nighttime lights (all vessels — including illegal ones with AIS off)
    """
    np.random.seed(42)
    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    
    records = []
    for d in dates:
        # AIS-tracked vessels (legal, 3-8 per night)
        n_ais = np.random.randint(3, 9)
        for _ in range(n_ais):
            records.append({
                "date": str(d.date()),
                "lat": np.random.uniform(MNP_BOUNDARY["lat_min"] - 0.2, MNP_BOUNDARY["lat_max"] + 0.2),
                "lon": np.random.uniform(MNP_BOUNDARY["lon_min"] - 0.2, MNP_BOUNDARY["lon_max"] + 0.2),
                "source": "ais",
                "vessel_id": f"AIS-{np.random.randint(1000, 9999)}",
                "inside_mnp": False,  # will compute below
            })

        # VIIRS nighttime light detections (all vessels, 5-12 per night)
        n_viirs = np.random.randint(5, 13)
        for _ in range(n_viirs):
            lat = np.random.uniform(MNP_BOUNDARY["lat_min"] - 0.2, MNP_BOUNDARY["lat_max"] + 0.2)
            lon = np.random.uniform(MNP_BOUNDARY["lon_min"] - 0.2, MNP_BOUNDARY["lon_max"] + 0.2)
            records.append({
                "date": str(d.date()),
                "lat": lat, "lon": lon,
                "source": "viirs",
                "vessel_id": None,
                "inside_mnp": False,
            })

        # Illegal vessels: VIIRS-only detections INSIDE MNP (0-2 per night, more in fishing season)
        is_fishing_season = d.month in [10, 11, 12, 1, 2, 3]
        n_illegal = np.random.choice([0, 0, 0, 1, 1, 2] if is_fishing_season else [0, 0, 0, 0, 0, 1])
        for _ in range(n_illegal):
            # These appear on VIIRS but NOT on AIS — transponder off
            zone = np.random.choice(ZONES)
            records.append({
                "date": str(d.date()),
                "lat": zone["lat"] + np.random.uniform(-0.05, 0.05),
                "lon": zone["lon"] + np.random.uniform(-0.05, 0.05),
                "source": "viirs_only",  # key flag: visible on satellite, no AIS
                "vessel_id": None,
                "inside_mnp": True,
            })

    df = pd.DataFrame(records)

    # Compute inside_mnp for all records
    df["inside_mnp"] = (
        (df["lat"] >= MNP_BOUNDARY["lat_min"]) & (df["lat"] <= MNP_BOUNDARY["lat_max"]) &
        (df["lon"] >= MNP_BOUNDARY["lon_min"]) & (df["lon"] <= MNP_BOUNDARY["lon_max"])
    )

    return df


def detect_illegal_fishing():
    print("Generating vessel detection data...")
    df = generate_vessel_data()
    print(f"Total detections: {len(df)}")

    # Flag suspicious: VIIRS-only detections inside MNP boundary
    suspicious = df[(df["source"] == "viirs_only") & (df["inside_mnp"])]
    print(f"Suspicious (VIIRS-only inside MNP): {len(suspicious)}")

    # Daily summary
    daily = df.groupby("date").agg(
        total_viirs=("source", lambda x: (x.isin(["viirs", "viirs_only"])).sum()),
        total_ais=("source", lambda x: (x == "ais").sum()),
        viirs_only_mnp=("source", lambda x: (x == "viirs_only").sum()),
        inside_mnp=("inside_mnp", "sum"),
    ).reset_index()

    daily["unidentified_gap"] = daily["total_viirs"] - daily["total_ais"]
    daily["illegal_flag"] = (daily["viirs_only_mnp"] > 0).astype(int)

    # Store
    conn = sqlite3.connect(settings.DB_PATH)
    conn.execute("DROP TABLE IF EXISTS vessel_detections")
    conn.execute("DROP TABLE IF EXISTS vessel_daily")
    df.to_sql("vessel_detections", conn, index=False)
    daily.to_sql("vessel_daily", conn, index=False)
    conn.commit()
    conn.close()

    # Summary
    flagged_days = daily["illegal_flag"].sum()
    total_suspicious = daily["viirs_only_mnp"].sum()
    print(f"\nIllegal Fishing Detection Summary:")
    print(f"  Period: {daily['date'].iloc[0]} to {daily['date'].iloc[-1]}")
    print(f"  Days with suspicious activity: {flagged_days} / {len(daily)}")
    print(f"  Total unidentified vessels in MNP: {total_suspicious}")
    print(f"  Avg VIIRS-AIS gap per day: {daily['unidentified_gap'].mean():.1f}")

    # Nearest zone for suspicious detections
    print(f"\nSuspicious detections near reef zones:")
    for _, det in suspicious.head(10).iterrows():
        nearest = min(ZONES, key=lambda z: ((z["lat"] - det["lat"])**2 + (z["lon"] - det["lon"])**2)**0.5)
        dist_km = ((nearest["lat"] - det["lat"])**2 + (nearest["lon"] - det["lon"])**2)**0.5 * 111
        print(f"  {det['date']} — Unidentified vessel {dist_km:.1f}km from {nearest['zone_name']}")

    return df, daily


if __name__ == "__main__":
    detect_illegal_fishing()