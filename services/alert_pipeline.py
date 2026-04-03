import json
import pandas as pd
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import settings
from config.zones import ALERT_SUPPRESSION_DAYS, ALERT_MIN_URGENCY, ALERT_MIN_SIGNALS

WEIGHTS = {"zscore": 0.25, "prophet": 0.25, "persistence": 0.20, "acceleration": 0.15, "dhw": 0.15}


def generate_alerts():
    conn = sqlite3.connect(settings.DB_PATH)
    df = pd.read_sql("SELECT * FROM reef_scored ORDER BY zone_id, date", conn)
    df["date"] = pd.to_datetime(df["date"])
    print(f"Loaded {len(df)} scored rows")

    action_cards = []
    last_alert = {}

    for zone_id, group in df.groupby("zone_id"):
        g = group.sort_values("date").reset_index(drop=True)

        for _, row in g.iterrows():
            # Gate 1: Confidence
            if row["urgency_score"] < ALERT_MIN_URGENCY:
                continue

            # Gate 2: Convergence
            if row["signals_firing"] < ALERT_MIN_SIGNALS:
                continue

            # Gate 3: Monsoon degradation — suppress low-confidence monsoon alerts
            if row["monsoon_confidence"] < 0.5 and row["urgency_score"] < 0.60:
                continue

            # Gate 4: Deduplication
            if zone_id in last_alert:
                days_since = (row["date"] - last_alert[zone_id]).days
                if days_since < ALERT_SUPPRESSION_DAYS:
                    continue

            last_alert[zone_id] = row["date"]

            # Action and timeline based on level
            if row["alert_level"] == "RED":
                action = "Deploy field monitoring team immediately"
                timeline = "Bleaching likely within 3-5 days if stress persists"
            elif row["alert_level"] == "ORANGE":
                action = "Increase monitoring frequency to daily"
                timeline = "Elevated risk — reassess in 3 days"
            else:
                action = "Log and monitor"
                timeline = "Watch for escalation over next 7 days"

            # ── Per-component contribution breakdown ──────────────────────────
            def _f(col):
                v = row.get(col)
                return round(float(v), 4) if v is not None and v == v else 0.0

            comp = {
                "zscore":       _f("comp_zscore"),
                "prophet":      _f("comp_prophet"),
                "persistence":  _f("comp_persistence"),
                "acceleration": _f("comp_acceleration"),
                "dhw":          _f("comp_dhw"),
            }

            signals_detail = {
                "urgency_score": round(float(row["urgency_score"]), 4),
                "components": {
                    "sst_zscore": {
                        "label":        "SST Z-Score Anomaly",
                        "raw_value":    _f("sst_zscore"),
                        "norm_score":   comp["zscore"],
                        "weight":       WEIGHTS["zscore"],
                        "contribution": round(comp["zscore"] * WEIGHTS["zscore"], 4),
                        "firing":       bool(_f("sst_zscore") > 1.5),
                    },
                    "prophet_residual": {
                        "label":        "Prophet Residual",
                        "raw_value":    _f("resid_zscore"),
                        "norm_score":   comp["prophet"],
                        "weight":       WEIGHTS["prophet"],
                        "contribution": round(comp["prophet"] * WEIGHTS["prophet"], 4),
                        "firing":       bool(_f("resid_zscore") > 2.0),
                    },
                    "persistence": {
                        "label":        "Consecutive Anomalous Days",
                        "raw_value":    int(_f("consec_anomalous_days")),
                        "norm_score":   comp["persistence"],
                        "weight":       WEIGHTS["persistence"],
                        "contribution": round(comp["persistence"] * WEIGHTS["persistence"], 4),
                        "firing":       bool(_f("consec_anomalous_days") > 3),
                    },
                    "acceleration": {
                        "label":        "7-Day Temperature Slope",
                        "raw_value":    _f("slope_7d"),
                        "norm_score":   comp["acceleration"],
                        "weight":       WEIGHTS["acceleration"],
                        "contribution": round(comp["acceleration"] * WEIGHTS["acceleration"], 4),
                        "firing":       bool(_f("slope_7d") > 0.1),
                    },
                    "dhw": {
                        "label":        "Degree Heating Weeks",
                        "raw_value":    _f("dhw"),
                        "norm_score":   comp["dhw"],
                        "weight":       WEIGHTS["dhw"],
                        "contribution": round(comp["dhw"] * WEIGHTS["dhw"], 4),
                        "firing":       bool(_f("dhw") > 0),
                    },
                },
            }

            firing_labels = [
                v["label"] for v in signals_detail["components"].values() if v["firing"]
            ]

            action_cards.append({
                "date":                  str(row["date"].date()),
                "zone_id":               zone_id,
                "zone_name":             row["zone_name"],
                "alert_level":           row["alert_level"],
                "urgency_score":         round(row["urgency_score"], 4),
                "sst":                   round(row["sst"], 2) if row["sst"] else None,
                "sst_anomaly":           round(row["sst_anom"], 2) if row["sst_anom"] else None,
                "dhw":                   round(row["dhw"], 2) if row["dhw"] else None,
                "signals_firing":        int(row["signals_firing"]),
                "signals_detail":        json.dumps(signals_detail),
                "consec_anomalous_days": int(row["consec_anomalous_days"]) if row["consec_anomalous_days"] else 0,
                "recommended_action":    action,
                "projected_timeline":    timeline,
                "precursor_match_score": None,
            })

    df_alerts = pd.DataFrame(action_cards)

    conn.execute("DELETE FROM reef_alerts")
    if len(df_alerts) > 0:
        df_alerts.to_sql("reef_alerts", conn, if_exists="append", index=False)
    conn.commit()
    conn.close()

    print(f"\nTotal action cards: {len(df_alerts)}")
    if len(df_alerts) > 0:
        print(f"\nBy level:\n{df_alerts['alert_level'].value_counts().to_string()}")
        print(f"\nBy zone:\n{df_alerts.groupby('zone_name')['alert_level'].value_counts().to_string()}")

        print(f"\n{'='*60}")
        print("TOP 5 ACTION CARDS")
        print(f"{'='*60}")
        for _, card in df_alerts.nlargest(5, "urgency_score").iterrows():
            detail = json.loads(card["signals_detail"])
            contribs = " | ".join(
                f"{k}: {v['contribution']:.3f}"
                for k, v in detail["components"].items()
            )
            print(f"""
  ALERT — {card['zone_name']}
    Date    : {card['date']}
    Level   : {card['alert_level']} (score: {card['urgency_score']})
    SST     : {card['sst']}°C  DHW: {card['dhw']} °C-weeks
    Signals : {card['signals_firing']}/5 — {", ".join(firing_labels)}
    Contrib : {contribs}
    Action  : {card['recommended_action']}
    Timeline: {card['projected_timeline']}
  {'-'*58}""")

    return df_alerts


if __name__ == "__main__":
    generate_alerts()
