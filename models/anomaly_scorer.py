import pandas as pd
import numpy as np
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import settings
from config.zones import URGENCY_WEIGHTS, ZSCORE_THRESHOLD, ZSCORE_SEVERE, PROPHET_RESIDUAL_THRESHOLD, MONSOON_MONTHS


def normalize(series, clip_max=None):
    if clip_max:
        series = series.clip(upper=clip_max)
    series = series.clip(lower=0)
    min_val, max_val = series.min(), series.max()
    if max_val == min_val:
        return series * 0
    return (series - min_val) / (max_val - min_val)


def _ensure_component_columns(conn):
    """Add comp_* columns to reef_scored if they don't exist yet (idempotent)."""
    existing = {row[1] for row in conn.execute("PRAGMA table_info(reef_scored)")}
    for col in ["comp_zscore", "comp_prophet", "comp_persistence", "comp_acceleration", "comp_dhw"]:
        if col not in existing:
            conn.execute(f"ALTER TABLE reef_scored ADD COLUMN {col} REAL")
    conn.commit()


def score_anomalies():
    conn = sqlite3.connect(settings.DB_PATH)
    _ensure_component_columns(conn)

    # Join features + prophet results
    df_feat = pd.read_sql("SELECT * FROM reef_features ORDER BY zone_id, date", conn)
    df_proph = pd.read_sql("SELECT date, zone_id, sst_predicted, resid_zscore, prophet_flag FROM reef_prophet", conn)

    df = df_feat.merge(df_proph, on=["date", "zone_id"], how="left")
    df["date"] = pd.to_datetime(df["date"])
    print(f"Loaded {len(df)} rows for scoring")

    all_scored = []

    for zone_id, group in df.groupby("zone_id"):
        g = group.sort_values("date").reset_index(drop=True)

        # 5 scoring components (normalized 0–1)
        c1 = normalize(g["sst_zscore"].fillna(0), clip_max=4)
        c2 = normalize(g["resid_zscore"].fillna(0), clip_max=4)
        c3 = normalize(g["consec_anomalous_days"].clip(upper=14))
        c4 = normalize(g["slope_7d"].fillna(0), clip_max=0.5)
        c5 = normalize(g["dhw"].fillna(0).clip(upper=8))

        # Store individual normalized component scores
        g["comp_zscore"]       = c1.round(4)
        g["comp_prophet"]      = c2.round(4)
        g["comp_persistence"]  = c3.round(4)
        g["comp_acceleration"] = c4.round(4)
        g["comp_dhw"]          = c5.round(4)

        g["urgency_score"] = (
            URGENCY_WEIGHTS["zscore"]       * c1 +
            URGENCY_WEIGHTS["prophet"]      * c2 +
            URGENCY_WEIGHTS["persistence"]  * c3 +
            URGENCY_WEIGHTS["acceleration"] * c4 +
            URGENCY_WEIGHTS["dhw"]          * c5
        ).round(4)

        # Alert level
        g["alert_level"] = g["urgency_score"].apply(
            lambda s: "RED" if s >= 0.65 else "ORANGE" if s >= 0.45 else "YELLOW" if s >= 0.25 else "GREEN"
        )

        # Convergence — how many independent signals agree
        g["signals_firing"] = (
            (g["sst_zscore"].fillna(0) > ZSCORE_THRESHOLD).astype(int) +
            (g["resid_zscore"].fillna(0) > PROPHET_RESIDUAL_THRESHOLD).astype(int) +
            (g["consec_anomalous_days"] > 3).astype(int) +
            (g["slope_7d"].fillna(0) > 0.1).astype(int) +
            (g["dhw"].fillna(0) > 0).astype(int)
        )
        g["convergence_met"] = (g["signals_firing"] >= 2).astype(int)

        # Monsoon confidence degradation
        g["monsoon_confidence"] = g["date"].dt.month.apply(
            lambda m: 0.4 if m in MONSOON_MONTHS else 1.0
        )

        all_scored.append(g)

    df_scored = pd.concat(all_scored).reset_index(drop=True)

    # Save — only columns matching reef_scored table
    scored_cols = [
        "date", "zone_id", "zone_name", "sst", "sst_anom", "dhw", "baa",
        "urgency_score", "alert_level", "signals_firing", "convergence_met",
        "consec_anomalous_days", "slope_7d", "resid_zscore", "sst_zscore",
        "sst_7d_mean", "sst_predicted", "monsoon_confidence",
        "comp_zscore", "comp_prophet", "comp_persistence", "comp_acceleration", "comp_dhw",
    ]
    conn.execute("DELETE FROM reef_scored")
    df_scored[scored_cols].to_sql("reef_scored", conn, if_exists="append", index=False)
    conn.commit()
    conn.close()

    # Summary
    summary = df_scored.groupby("alert_level").size()
    print(f"\nScoring complete. {len(df_scored)} rows")
    print(f"\nAlert distribution:\n{summary.to_string()}")

    top5 = df_scored.nlargest(5, "urgency_score")[["date", "zone_name", "sst", "urgency_score", "alert_level", "signals_firing"]]
    print(f"\nTop 5 urgency days:\n{top5.to_string(index=False)}")

    return df_scored


if __name__ == "__main__":
    score_anomalies()
