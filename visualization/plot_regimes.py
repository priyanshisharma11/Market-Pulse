
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os

DATA_PATH = "data/processed/kmeans_regimes.csv"

OUTPUT_DIR = "visualization"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def plot_market_regimes():

    df = pd.read_csv(DATA_PATH)

    df.columns = df.columns.str.strip().str.lower()

    date_col = "date" if "date" in df.columns else "datetime"

    df[date_col] = pd.to_datetime(df[date_col])

    df = df.sort_values(date_col)

    # Give clusters meaningful names
    regime_names = {
        0: "Bullish",
        1: "Bearish",
        2: "Sideways",
        3: "Extreme Bearish"
    }

    df["regime_name"] = df["regime"].map(regime_names)

    # --------------------------------
    # 1. Market price with regimes
    # --------------------------------

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df[date_col],
            y=df["close"],
            mode="lines",
            name="NIFTY 50",
            line=dict(color="grey", width=1.5)
        )
    )

    for regime, name in regime_names.items():

        subset = df[df["regime"] == regime]

        fig.add_trace(
            go.Scatter(
                x=subset[date_col],
                y=subset["close"],
                mode="markers",
                name=name,
                marker=dict(size=5),
            )
        )

    fig.update_layout(
        title="NIFTY 50 — K-Means Market Regime Detection",
        xaxis_title="Date",
        yaxis_title="NIFTY 50 Closing Price",
        template="plotly_dark",
        hovermode="x unified"
    )

    fig.write_html(
        f"{OUTPUT_DIR}/kmeans_regimes.html"
    )

    fig.show()

    # --------------------------------
    # 2. Cluster scatter plot
    # --------------------------------

    scatter = px.scatter(
        df,
        x="daily_return",
        y="volatility_20",
        color="regime_name",
        hover_data=[date_col, "momentum_20", "rsi_14"],
        title="Market Regimes: Return vs Volatility",
        template="plotly_dark"
    )

    scatter.update_layout(
        xaxis_title="Daily Return",
        yaxis_title="20-Day Annualised Volatility"
    )

    scatter.write_html(
        f"{OUTPUT_DIR}/kmeans_cluster_scatter.html"
    )

    scatter.show()

    # --------------------------------
    # 3. Inspect extreme bearish dates
    # --------------------------------

    extreme = df[df["regime"] == 3]

    print("\nExtreme Bearish Regime Observations:")
    print(
        extreme[
            [date_col, "close", "daily_return",
             "volatility_20", "momentum_20"]
        ].to_string(index=False)
    )

    print("\nVisualisations saved successfully!")


if __name__ == "__main__":
    plot_market_regimes()
