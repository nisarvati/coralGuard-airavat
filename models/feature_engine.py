import numpy as np
import pandas as pd
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import settings
from config.zones import ZSCORE_THRESHOLD


def rolling_slope(series, window):
    slopes = [np.nan] * len(series)
    for i in range(window - 1, len(series)):
        y = series.iloc[i - window + 1 : i + 1].values
        x = np.arange(window)
        if np.any(np.isnan(y)):
            continue
        slopes[i] = round(np.polyfit(x, y, 1)[0], 4)
    return slopes


def compute_features():
    conn = sqlite3.connect(settings.DB_PATH)
    df = pd.read_sql("SELECT * FROM reef_observations ORDER BY zone_id, date", conn)
    df["date"] = pd.to_datetime(df["date"])
    print(f"Loaded {len(df)} observations")

    feature_dfs = []

    for zone_id, group in df.groupby("zone_id"):
        g = group.sort_values("date").reset_index(drop=True)

        # Monthly baseline
        g["month"] = g["date"].dt.month
        monthly_mean = g.groupby("month")["sst"].transform("mean")
        monthly_std = g.groupby("month")["sst"].transform("std")

        # Z-score
        g["sst_zscore"] = ((g["sst"] - monthly_mean) / monthly_std).round(4)

        # Day-over-day change
        g["sst_delta"] = g["sst"].diff().round(4)

        # Rolling slopes
        g["slope_7d"] = rolling_slope(g["sst"], 7)
        g["slope_14d"] = rolling_slope(g["sst"], 14)

        # Consecutive anomalous days
        g["is_anom"] = (g["sst_zscore"] > ZSCORE_THRESHOLD).astype(int)
        consec = []
        count = 0
        for val in g["is_anom"]:
            count = count + 1 if val == 1 else 0
            consec.append(count)
        g["consec_anomalous_days"] = consec

        # 7-day rolling mean
        g["sst_7d_mean"] = g["sst"].rolling(7, min_periods=1).mean().round(3)

        g = g.drop(columns=["month", "is_anom"])
        feature_dfs.append(g)

    df_features = pd.concat(feature_dfs).reset_index(drop=True)

    # Store
    conn.execute("DELETE FROM reef_features")
    df_features.to_sql("reef_features", conn, if_exists="append", index=False)
    conn.commit()
    conn.close()

    print(f"Features computed and stored: {len(df_features)} rows")
    return df_features


if __name__ == "__main__":
    compute_features()