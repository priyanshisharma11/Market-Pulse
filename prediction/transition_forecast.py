import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px

# -----------------------------------------
# 1. Load trained HMM and its predictions
# -----------------------------------------

MODEL_PATH = "saved_models/hmm_model.pkl"
DATA_PATH = "data/processed/hmm_regimes.csv"

saved = joblib.load(MODEL_PATH)

model = saved["model"]
state_names = saved["state_names"]

df = pd.read_csv(DATA_PATH)

n_states = model.n_components

probability_columns = [
    f"hmm_probability_{i}" for i in range(n_states)
]

# Check that the required probabilities exist
missing_columns = [
    col for col in probability_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing probability columns: {missing_columns}. "
        "Run the HMM training script again."
    )

# -----------------------------------------
# 2. Get the latest filtered probabilities
# -----------------------------------------

current_probabilities = (
    df.iloc[-1][probability_columns]
    .to_numpy(dtype=float)
)

# Normalise to protect against small rounding errors
current_probabilities = (
    current_probabilities / current_probabilities.sum()
)

current_state = int(np.argmax(current_probabilities))

print("\nLatest observed market regime:")
print(state_names[current_state])

print("\nCurrent filtered state probabilities:")

for state in range(n_states):
    print(
        f"{state_names[state]}: "
        f"{current_probabilities[state]:.2%}"
    )

# -----------------------------------------
# 3. Forecast future regime probabilities
# -----------------------------------------

transition_matrix = model.transmat_

forecast_horizons = {
    "Next trading day": 1,
    "Next 5 trading days": 5,
    "Next 20 trading days": 20
}

forecast_records = []

for horizon_name, days in forecast_horizons.items():

    # pi(t+h) = pi(t) * A^h
    future_probabilities = (
        current_probabilities
        @ np.linalg.matrix_power(transition_matrix, days)
    )

    # Normalise for numerical precision
    future_probabilities = (
        future_probabilities / future_probabilities.sum()
    )

    for state in range(n_states):

        forecast_records.append({
            "forecast_horizon": horizon_name,
            "trading_days": days,
            "state": state,
            "regime": state_names[state],
            "probability": future_probabilities[state]
        })

# -----------------------------------------
# 4. Save forecast results
# -----------------------------------------

forecast_df = pd.DataFrame(forecast_records)

os.makedirs("data/processed", exist_ok=True)
os.makedirs("prediction", exist_ok=True)

forecast_df.to_csv(
    "data/processed/transition_forecast.csv",
    index=False
)

print("\nTransition forecasts:")

for horizon_name in forecast_horizons:

    print(f"\n{horizon_name}:")

    horizon_data = forecast_df[
        forecast_df["forecast_horizon"] == horizon_name
    ].sort_values("probability", ascending=False)

    for _, row in horizon_data.iterrows():

        print(
            f"{row['regime']}: "
            f"{row['probability']:.2%}"
        )

# -----------------------------------------
# 5. Visualise next trading day forecast
# -----------------------------------------

one_day_forecast = forecast_df[
    forecast_df["forecast_horizon"] == "Next trading day"
].sort_values("probability", ascending=False)

fig = px.bar(
    one_day_forecast,
    x="regime",
    y="probability",
    text="probability",
    title="Market Regime Probability Forecast - Next Trading Day",
    labels={
        "regime": "Predicted Market Regime",
        "probability": "Probability"
    }
)

fig.update_traces(
    texttemplate="%{text:.1%}",
    textposition="outside"
)

fig.update_layout(
    template="plotly_dark",
    yaxis=dict(
        tickformat=".0%",
        range=[0, 1.15]
    )
)

fig.write_html(
    "visualization/transition_forecast.html"
)

print("\nForecast saved successfully!")
print("CSV: data/processed/transition_forecast.csv")
print("Chart: visualization/transition_forecast.html")
