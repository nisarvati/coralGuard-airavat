import json
import pandas as pd
import sqlite3
import sys
from pathlib import Path
from groq import Groq

sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import settings

SYSTEM_PROMPT = """You are CoralGuard, an AI assistant for marine rangers monitoring
coral reef health in the Gulf of Kutch Marine National Park, India.

You receive a structured JSON snapshot of all reef zone conditions and answer
ranger queries with ranked, explainable, action-oriented responses.

Rules:
- Rank zones by urgency_score (highest first)
- Cite specific numbers: SST, DHW, anomaly values, signals firing
- Be concise — rangers need quick actionable intelligence
- Flag any zone with alert_level RED or ORANGE
- Compare to historical data when relevant
- End with one clear recommended action for the top priority zone
- If monsoon_confidence is low, mention data reliability concerns"""


def get_state_snapshot():
    conn = sqlite3.connect(settings.DB_PATH)
    latest = pd.read_sql("""
        SELECT zone_name, date, sst, sst_anom, dhw, baa,
               urgency_score, alert_level, signals_firing,
               consec_anomalous_days, slope_7d, resid_zscore,
               monsoon_confidence
        FROM reef_scored
        WHERE date = (SELECT MAX(date) FROM reef_scored)
        ORDER BY urgency_score DESC
    """, conn)
    recent_alerts = pd.read_sql("""
        SELECT zone_name, date, alert_level, urgency_score,
               sst, sst_anomaly, dhw, signals_detail, recommended_action
        FROM reef_alerts ORDER BY urgency_score DESC LIMIT 10
    """, conn)
    forecasts = pd.read_sql("""
        SELECT zone_name, forecast_date, sst_predicted, ci_lower, ci_upper,
               bleaching_probability
        FROM reef_forecast ORDER BY zone_name, forecast_date LIMIT 30
    """, conn)
    conn.close()
    return {
        "current_date": str(latest["date"].iloc[0]) if len(latest) > 0 else "unknown",
        "zone_status": latest.to_dict(orient="records"),
        "top_alerts": recent_alerts.to_dict(orient="records"),
        "forecasts_next_30d": forecasts.to_dict(orient="records"),
    }


def interactive_chat():
    api_key = settings.GROQ_API_KEY if hasattr(settings, 'GROQ_API_KEY') else None
    if not api_key:
        import os
        api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        print("Error: Set GROQ_API_KEY in your .env file")
        return

    client = Groq(api_key=api_key)
    state = get_state_snapshot()
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    print("=" * 60)
    print("CoralGuard — Gulf of Kutch Reef Monitoring")
    print("Type your query. Type 'exit' to quit.")
    print("=" * 60)

    first_turn = True
    while True:
        query = input("\nRanger: ").strip()
        if query.lower() in ["exit", "quit", "q"]:
            print("Session ended.")
            break
        if not query:
            continue

        if first_turn:
            prompt = f"State snapshot:\n{json.dumps(state, indent=2, default=str)}\n\nRanger query: {query}"
            first_turn = False
        else:
            prompt = query

        messages.append({"role": "user", "content": prompt})

        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            max_tokens=600,
            temperature=0.3,
        )

        answer = response.choices[0].message.content
        messages.append({"role": "assistant", "content": answer})
        print(f"\nCoralGuard: {answer}")


if __name__ == "__main__":
    interactive_chat()