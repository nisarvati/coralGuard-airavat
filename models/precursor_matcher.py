import pandas as pd
import numpy as np
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import settings

KNOWN_EVENTS = [
    {"label": "Jul 2024 Heat Event", "peak_date": "2024-07-20", "window_days": 14},
    {"label": "Aug 2024 Ajad Stress", "peak_date": "2024-08-23", "window_days": 14},
    {"label": "Aug 2025 Multi-Zone", "peak_date": "2025-08-19", "window_days": 14},
]


def extract_window(df, zone_id, end_date, window_days=14):
    end = pd.to_datetime(end_date)
    start = end - pd.Timedelta(days=window_days)
    mask = (df["zone_id"] == zone_id) & (df["date"] > start) & (df["date"] <= end)
    window = df[mask].sort_values("date")["sst"].dropna().values
    return window


def pearson_similarity(a, b):
    min_len = min(len(a), len(b))
    if min_len < 5:
        return 0.0
    a, b = a[:min_len], b[:min_len]
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return max(0, round(float(np.corrcoef(a, b)[0, 1]), 4))


def dtw_similarity(a, b):
    try:
        from dtaidistance import dtw
        min_len = min(len(a), len(b))
        if min_len < 5:
            return 0.0
        a2 = a[:min_len].astype(np.double)
        b2 = b[:min_len].astype(np.double)
        distance = dtw.distance(a2, b2)
        max_possible = np.sqrt(min_len) * max(np.std(a2), np.std(b2)) * 3
        if max_possible == 0:
            return 0.0
        return round(max(0, 1 - (distance / max_possible)), 4)
    except ImportError:
        return pearson_similarity(a, b)


def match_precursors():
    conn = sqlite3.connect(settings.DB_PATH)
    df = pd.read_sql("SELECT date, zone_id, zone_name, sst FROM reef_features ORDER BY zone_id, date", conn)
    df["date"] = pd.to_datetime(df["date"])
    print(f"Loaded {len(df)} rows")

    # Build fingerprint library
    library = []
    for event in KNOWN_EVENTS:
        for zone_id in df["zone_id"].unique():
            pattern = extract_window(df, zone_id, event["peak_date"], event["window_days"])
            if len(pattern) >= 10:
                library.append({
                    "event_label": event["label"],
                    "zone_id": zone_id,
                    "peak_date": event["peak_date"],
                    "pattern": pattern,
                })
    print(f"Built {len(library)} fingerprints")

    # Debug: verify fingerprints have data
    for fp in library[:3]:
        print(f"  Fingerprint: {fp['zone_id']} / {fp['event_label']} — {len(fp['pattern'])} points, range {fp['pattern'].min():.1f}-{fp['pattern'].max():.1f}")

    # Match current 14-day window against library
    latest_date = df["date"].max()
    print(f"Matching against current window ending {latest_date.date()}")

    results = []
    for zone_id in df["zone_id"].unique():
        current_window = extract_window(df, zone_id, str(latest_date.date()), 14)
        zone_name = df[df["zone_id"] == zone_id]["zone_name"].iloc[0]

        print(f"  {zone_name}: current window has {len(current_window)} points", end="")

        if len(current_window) < 5:
            print(" — too short, skipping")
            results.append({
                "zone_id": zone_id, "zone_name": zone_name,
                "date": str(latest_date.date()),
                "best_match_event": None, "best_match_date": "",
                "match_score": 0, "match_method": "",
            })
            continue

        best_match = {"score": 0, "event": None, "peak_date": None, "method": None}

        for fingerprint in library:
            if fingerprint["zone_id"] != zone_id:
                continue

            corr_score = pearson_similarity(current_window, fingerprint["pattern"])
            dtw_score = dtw_similarity(current_window, fingerprint["pattern"])
            score = max(corr_score, dtw_score)
            method = "DTW" if dtw_score >= corr_score else "Correlation"

            if score > best_match["score"]:
                best_match = {
                    "score": score,
                    "event": fingerprint["event_label"],
                    "peak_date": fingerprint["peak_date"],
                    "method": method,
                }

        score_pct = best_match["score"] * 100
        print(f" — best: {score_pct:.0f}% ({best_match['event']}, {best_match['method']})")

        results.append({
            "zone_id": zone_id, "zone_name": zone_name,
            "date": str(latest_date.date()),
            "best_match_event": best_match["event"],
            "best_match_date": best_match.get("peak_date", ""),
            "match_score": best_match["score"],
            "match_method": best_match.get("method", ""),
        })

    df_results = pd.DataFrame(results)

    # Update alerts
    for _, row in df_results.iterrows():
        conn.execute("""
            UPDATE reef_alerts SET precursor_match_score = ?
            WHERE zone_id = ? AND date = (SELECT MAX(date) FROM reef_alerts WHERE zone_id = ?)
        """, (row["match_score"], row["zone_id"], row["zone_id"]))
    conn.commit()
    conn.close()

    print(f"\nSummary:")
    for _, row in df_results.iterrows():
        score_pct = row["match_score"] * 100
        status = "⚠️  HIGH" if score_pct > 70 else "🔍 Moderate" if score_pct > 50 else "✅ Low"
        event = row["best_match_event"] or "None"
        print(f"  {row['zone_name']:20s} — {score_pct:.0f}% match to {event} {status}")

    return df_results


if __name__ == "__main__":
    match_precursors()