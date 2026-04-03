import pandas as pd
import numpy as np
import sqlite3
import warnings
import sys
from pathlib import Path
from scipy import stats

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import settings
from config.zones import ZONES, DHW_BLEACH
from prophet import Prophet


def train_and_forecast():
    conn = sqlite3.connect(settings.DB_PATH)
    df = pd.read_sql("SELECT * FROM reef_features ORDER BY zone_id, date", conn)
    df["date"] = pd.to_datetime(df["date"])
    print(f"Loaded {len(df)} feature rows")

    all_prophet = []
    all_forecasts = []

    for zone_id, group in df.groupby("zone_id"):
        g = group.sort_values("date").reset_index(drop=True)
        zone_name = g["zone_name"].iloc[0]

        # Train Prophet on SST
        prophet_df = g[["date", "sst"]].rename(columns={"date": "ds", "sst": "y"}).dropna()
        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False,
            interval_width=0.80,
            changepoint_prior_scale=0.05,
        )
        model.fit(prophet_df)

        # In-sample predictions
        forecast = model.predict(prophet_df[["ds"]])
        g["sst_predicted"] = forecast["yhat"].values
        g["sst_residual"] = g["sst"] - g["sst_predicted"]
        g["ci_lower"] = forecast["yhat_lower"].values
        g["ci_upper"] = forecast["yhat_upper"].values

        resid_std = g["sst_residual"].std()
        resid_mean = g["sst_residual"].mean()
        g["resid_zscore"] = ((g["sst_residual"] - resid_mean) / resid_std).round(4)
        g["prophet_flag"] = (g["resid_zscore"] > 2.0).astype(int)

        flagged = g["prophet_flag"].sum()
        print(f"  {zone_id:12s} — trained. Flagged: {flagged} days ({flagged/len(g)*100:.1f}%)")
        all_prophet.append(g)

        # Forward forecast — 30 days ahead
        future = model.make_future_dataframe(periods=30)
        future_forecast = model.predict(future).tail(30)
        last_date = str(g["date"].max().date())

        for _, row in future_forecast.iterrows():
            mean = row["yhat"]
            upper = row["yhat_upper"]
            lower = row["yhat_lower"]

            # Bleaching probability: chance SST exceeds coral stress threshold
            # Gulf of Kutch corals bleach when SST > ~29.5°C sustained
            BLEACHING_SST = 29.5
            std_est = (upper - lower) / 2.56  # 80% CI = ±1.28 std
            if std_est > 0:
                prob = 1 - stats.norm.cdf(BLEACHING_SST, loc=mean, scale=std_est)
            else:
                prob = 0.0 if mean < BLEACHING_SST else 1.0

            all_forecasts.append({
                "generated_date": last_date,
                "forecast_date": str(row["ds"].date()),
                "zone_id": zone_id,
                "zone_name": zone_name,
                "sst_predicted": round(mean, 3),
                "ci_lower": round(lower, 3),
                "ci_upper": round(upper, 3),
                "dhw_predicted": None,
                "bleaching_probability": round(prob, 4),
            })

    # Save prophet results — only columns that match the table
    df_prophet = pd.concat(all_prophet).reset_index(drop=True)
    prophet_cols = ["date", "zone_id", "zone_name", "sst", "sst_predicted",
                    "sst_residual", "ci_lower", "ci_upper", "resid_zscore", "prophet_flag"]
    conn.execute("DELETE FROM reef_prophet")
    df_prophet[prophet_cols].to_sql("reef_prophet", conn, if_exists="append", index=False)

    # Save forecasts
    df_forecast = pd.DataFrame(all_forecasts)
    conn.execute("DELETE FROM reef_forecast")
    df_forecast.to_sql("reef_forecast", conn, if_exists="append", index=False)

    conn.commit()
    conn.close()

    print(f"\nProphet complete. {len(df_prophet)} rows scored, {len(df_forecast)} forecast rows")
    return df_prophet, df_forecast


if __name__ == "__main__":
    train_and_forecast()