
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ==========================================
# MARKETPULSE - EXPLORATORY DATA ANALYSIS
# ==========================================

DATA_PATH = "data/processed/processed_data.csv"

def perform_eda():

    df = pd.read_csv(DATA_PATH)

    df["date"] = pd.to_datetime(df["date"])

    print("\n========== DATASET INFORMATION ==========")

    print("\nShape:", df.shape)

    print("\nData types:")
    print(df.dtypes)

    print("\nStatistical summary:")
    print(df.describe())

    print("\nCorrelation between important features:")

    features = [
        "daily_return",
        "log_return",
        "volatility_20",
        "momentum_20",
        "rsi_14"
    ]

    print(df[features].corr())

    # ======================================
    # CREATE SUBPLOTS
    # ======================================

    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=[
            "NIFTY 50 Closing Price",
            "Daily Returns",
            "20-Day Rolling Volatility",
            "RSI (14)"
        ]
    )

    # Closing price
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["close"],
            name="Closing Price"
        ),
        row=1,
        col=1
    )

    # Daily returns
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["daily_return"],
            name="Daily Returns"
        ),
        row=2,
        col=1
    )

    # Volatility
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["volatility_20"],
            name="Volatility"
        ),
        row=3,
        col=1
    )

    # RSI
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["rsi_14"],
            name="RSI"
        ),
        row=4,
        col=1
    )

    fig.update_layout(
        title="MarketPulse - NIFTY 50 Market Analysis",
        height=1000,
        showlegend=True,
        template="plotly_dark"
    )

    fig.update_yaxes(title_text="Price", row=1, col=1)
    fig.update_yaxes(title_text="Returns", row=2, col=1)
    fig.update_yaxes(title_text="Volatility", row=3, col=1)
    fig.update_yaxes(title_text="RSI", row=4, col=1)

    fig.show()

if __name__ == "__main__":
    perform_eda()