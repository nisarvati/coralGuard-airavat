import xarray as xr
import numpy as np
import pandas as pd
import sqlite3
import requests
from io import BytesIO
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import settings
from config.zones import ZONES


def build_url(start_date, end_date):
    base = settings.ERDDAP_BASE + ".nc?"
    lat = f"[({settings.LAT_MAX}):1:({settings.LAT_MIN})]"
    lon = f"[({settings.LON_MIN}):1:({settings.LON_MAX})]"
    time = f"[({start_date}T00:00:00Z):1:({end_date}T00:00:00Z)]"
    variables = ["CRW_SST", "CRW_SSTANOMALY", "CRW_HOTSPOT", "CRW_DHW", "CRW_BAA"]
    query = ",".join([f"{v}{time}{lat}{lon}" for v in variables])
    return base + query


def get_nearest_valid_pixel(data, lat, lon, lats, lons, search_radius=3):
    lat_idx = int(np.argmin(np.abs(lats - lat)))
    lon_idx = int(np.argmin(np.abs(lons - lon)))
    sst_grid = data["CRW_SST"]

    for r in range(search_radius + 1):
        for dlat in range(-r, r + 1):
            for dlon in range(-r, r + 1):
                i, j = lat_idx + dlat, lon_idx + dlon
                if 0 <= i < len(lats) and 0 <= j < len(lons):
                    if not np.isnan(sst_grid[i, j]):
                        return {
                            "sst":      float(data["CRW_SST"][i, j]),
                            "sst_anom": float(data["CRW_SSTANOMALY"][i, j]),
                            "hotspot":  float(data["CRW_HOTSPOT"][i, j]),
                            "dhw":      float(data["CRW_DHW"][i, j]),
                            "baa":      float(data["CRW_BAA"][i, j]),
                        }
    return {k: np.nan for k in ["sst", "sst_anom", "hotspot", "dhw", "baa"]}


def process_dataset(ds):
    lats = ds.latitude.values
    lons = ds.longitude.values
    times = ds.time.values
    rows = []

    for t_idx, t in enumerate(times):
        date_str = str(pd.Timestamp(t).date())
        day_data = {
            "CRW_SST":        ds["CRW_SST"].values[t_idx],
            "CRW_SSTANOMALY": ds["CRW_SSTANOMALY"].values[t_idx],
            "CRW_HOTSPOT":    ds["CRW_HOTSPOT"].values[t_idx],
            "CRW_DHW":        ds["CRW_DHW"].values[t_idx],
            "CRW_BAA":        ds["CRW_BAA"].values[t_idx],
        }

        for zone in ZONES:
            vals = get_nearest_valid_pixel(day_data, zone["lat"], zone["lon"], lats, lons)
            vals["date"] = date_str
            vals["zone_id"] = zone["zone_id"]
            vals["zone_name"] = zone["zone_name"]
            rows.append(vals)

        if (t_idx + 1) % 100 == 0:
            print(f"    Processed {t_idx + 1}/{len(times)} days")

    return pd.DataFrame(rows)


def download_and_store():
    # Download in yearly chunks to avoid timeout
    chunks = [
        ("2022-01-01", "2022-12-31"),
        ("2023-01-01", "2023-12-31"),
        ("2024-01-01", "2024-12-31"),
        ("2025-01-01", "2025-12-31"),
    ]

    conn = sqlite3.connect(settings.DB_PATH)
    pass

    total_rows = 0

    for start, end in chunks:
        print(f"\n--- Downloading {start} to {end} ---")
        url = build_url(start, end)

        try:
            response = requests.get(url, timeout=600)
            response.raise_for_status()
            print(f"  Downloaded: {len(response.content) / 1024 / 1024:.1f} MB")

            ds = xr.open_dataset(BytesIO(response.content))
            df = process_dataset(ds)

            df.to_sql("reef_observations", conn, if_exists="append", index=False)
            conn.commit()
            total_rows += len(df)
            print(f"  Stored {len(df)} rows")

        except Exception as e:
            print(f"  FAILED: {e}")
            print(f"  Skipping {start} to {end}, continuing...")
            continue

    conn.close()
    print(f"\nDone. Total rows stored: {total_rows}")


def fetch_latest():
    print("Fetching latest data...")
    url = build_url("last", "last")
    response = requests.get(url, timeout=120)
    response.raise_for_status()

    ds = xr.open_dataset(BytesIO(response.content))
    df = process_dataset(ds)

    conn = sqlite3.connect(settings.DB_PATH)
    for _, row in df.iterrows():
        conn.execute(
            "INSERT OR REPLACE INTO reef_observations VALUES (?,?,?,?,?,?,?,?)",
            (row["date"], row["zone_id"], row["zone_name"],
             row["sst"], row["sst_anom"], row["hotspot"], row["dhw"], row["baa"])
        )
    conn.commit()
    conn.close()
    print(f"Latest data stored: {len(df)} rows")
    return df


if __name__ == "__main__":
    download_and_store()