
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

DATA_PATH = "data/processed/gmm_regimes.csv"

OUTPUT_DIR = "visualization"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def plot_gmm():

    df = pd.read_csv(DATA_PATH)

    df.columns = df.columns.str.strip().str.lower()

    date_col = "date" if "date" in df.columns else "datetime"

    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col)

    regime_names = {
        0: "Weak / Bearish",
        1: "Bullish",
        2: "Sideways",
        3: "Extreme Bearish"
    }

    colors = {
        0: "#E5A000",
        1: "#16A34A",
        2: "#3B82F6",
        3: "#DC2626"
    }

    df["regime_name"] = df["gmm_regime"].map(regime_names)

    # --------------------------------
    # 1. Price with GMM regimes
    # --------------------------------

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df[date_col],
            y=df["close"],
            mode="lines",
            name="NIFTY 50",
            line=dict(color="white", width=1)
        )
    )

    for regime, name in regime_names.items():

        subset = df[df["gmm_regime"] == regime]

        fig.add_trace(
            go.Scatter(
                x=subset[date_col],
                y=subset["close"],
                mode="markers",
                name=name,
                marker=dict(
                    size=5,
                    color=colors[regime]
                )
            )
        )

    fig.update_layout(
        title="NIFTY 50 — GMM Market Regime Detection",
        xaxis_title="Date",
        yaxis_title="Closing Price",
        template="plotly_dark",
        hovermode="x unified"
    )

    fig.write_html(
        f"{OUTPUT_DIR}/gmm_regimes.html"
    )

    fig.show()

    # --------------------------------
    # 2. Membership probabilities
    # --------------------------------

    fig2 = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        subplot_titles=[
            "Weak / Bearish Probability",
            "Bullish Probability",
            "Sideways Probability",
            "Extreme Bearish Probability"
        ],
        vertical_spacing=0.07
    )

    for i in range(4):

        fig2.add_trace(
            go.Scatter(
                x=df[date_col],
                y=df[f"gmm_probability_{i}"],
                mode="lines",
                name=regime_names[i],
                line=dict(color=colors[i], width=1.3)
            ),
            row=i + 1,
            col=1
        )

        fig2.update_yaxes(
            range=[0, 1],
            title_text="Probability",
            row=i + 1,
            col=1
        )

    fig2.update_layout(
        title="GMM — Market Regime Membership Probabilities",
        height=950,
        template="plotly_dark",
        showlegend=False
    )

    fig2.write_html(
        f"{OUTPUT_DIR}/gmm_probabilities.html"
    )

    fig2.show()

    print("\nGMM visualisations saved successfully!")


if __name__ == "__main__":
    plot_gmm()
