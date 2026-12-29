import os
import joblib
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# -----------------------------------------
# 1. Load HMM results
# -----------------------------------------

DATA_PATH = "data/processed/hmm_regimes.csv"
MODEL_PATH = "saved_models/hmm_model.pkl"

df = pd.read_csv(DATA_PATH)

saved = joblib.load(MODEL_PATH)

model = saved["model"]
state_names = saved["state_names"]

# Identify date and price columns
date_column = next(
    col for col in ["date", "datetime", "Date", "Datetime"]
    if col in df.columns
)

price_column = next(
    col for col in ["close", "Close", "adj close", "Adj Close"]
    if col in df.columns
)

df[date_column] = pd.to_datetime(df[date_column])
df = df.sort_values(date_column).reset_index(drop=True)

os.makedirs("visualization", exist_ok=True)

# -----------------------------------------
# 2. Market regime timeline
# -----------------------------------------

colors = {
    "Bullish": "#16A34A",
    "Bearish": "#DC2626",
    "Sideways": "#EAB308",
    "High Volatility": "#9333EA"
}

fig1 = go.Figure()

# Price line
fig1.add_trace(
    go.Scatter(
        x=df[date_column],
        y=df[price_column],
        mode="lines",
        name="NIFTY 50",
        line=dict(color="lightgray", width=1.5)
    )
)

# Colour individual observations by predicted regime
for regime, color in colors.items():

    regime_data = df[df["hmm_regime"] == regime]

    fig1.add_trace(
        go.Scatter(
            x=regime_data[date_column],
            y=regime_data[price_column],
            mode="markers",
            name=regime,
            marker=dict(color=color, size=4)
        )
    )

fig1.update_layout(
    title="NIFTY 50 - HMM Market Regime Detection",
    xaxis_title="Date",
    yaxis_title="NIFTY 50 Price",
    template="plotly_dark",
    hovermode="x unified"
)

fig1.write_html("visualization/hmm_regime_timeline.html")

# -----------------------------------------
# 3. Transition probability heatmap
# -----------------------------------------

transition_matrix = model.transmat_

state_labels = [
    state_names[i] for i in range(model.n_components)
]

fig2 = go.Figure(
    data=go.Heatmap(
        z=transition_matrix,
        x=state_labels,
        y=state_labels,
        colorscale="Viridis",
        zmin=0,
        zmax=1,
        text=[
            [f"{value:.2%}" for value in row]
            for row in transition_matrix
        ],
        texttemplate="%{text}",
        colorbar=dict(title="Probability")
    )
)

fig2.update_layout(
    title="HMM State Transition Probability Matrix",
    xaxis_title="Next State",
    yaxis_title="Current State",
    template="plotly_dark"
)

fig2.write_html("visualization/hmm_transition_heatmap.html")

# -----------------------------------------
# 4. Regime probability timeline
# -----------------------------------------

fig3 = make_subplots(
    rows=4,
    cols=1,
    shared_xaxes=True,
    subplot_titles=[
        state_names[i] for i in range(model.n_components)
    ],
    vertical_spacing=0.06
)

for state in range(model.n_components):

    probability_column = f"hmm_probability_{state}"

    fig3.add_trace(
        go.Scatter(
            x=df[date_column],
            y=df[probability_column],
            mode="lines",
            name=state_names[state],
            line=dict(
                color=colors[state_names[state]],
                width=1.5
            )
        ),
        row=state + 1,
        col=1
    )

    fig3.update_yaxes(
        title_text="Probability",
        range=[0, 1],
        row=state + 1,
        col=1
    )

fig3.update_layout(
    title="HMM - Hidden State Probabilities Over Time",
    height=900,
    template="plotly_dark",
    showlegend=False,
    hovermode="x unified"
)

fig3.write_html("visualization/hmm_probability_timeline.html")

# -----------------------------------------
# 5. Completion
# -----------------------------------------

print("\nHMM visualisations generated successfully!")

print("1. visualization/hmm_regime_timeline.html")
print("2. visualization/hmm_transition_heatmap.html")
print("3. visualization/hmm_probability_timeline.html")