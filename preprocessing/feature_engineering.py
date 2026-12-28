
import pandas as pd
import numpy as np
import os

# ==========================================
# MARKETPULSE - FEATURE ENGINEERING
# ==========================================

INPUT_PATH = "data/raw/nifty50.csv"
OUTPUT_PATH = "data/processed/processed_data.csv"


def calculate_rsi(prices, period=14):

    # Calculate daily price changes
    delta = prices.diff()

    # Separate gains and losses
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    # Calculate average gains and losses
    avg_gain = gains.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    avg_loss = losses.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    # Calculate relative strength
    rs = avg_gain / avg_loss

    # Calculate RSI
    rsi = 100 - (100 / (1 + rs))

    # Handle cases with no losses
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss > 0), 0)

    return rsi


def create_features():

    print("Loading NIFTY 50 data...")

    # Load raw dataset
    df = pd.read_csv(INPUT_PATH)
    df.columns = df.columns.str.strip().str.lower()

    # Convert date column
    date_column = "date" if "date" in df.columns else "datetime"
    df[date_column] = pd.to_datetime(df[date_column])

    # Sort chronologically
    df = df.sort_values(date_column).reset_index(drop=True)

    # Ensure closing price is numeric
    df["close"] = pd.to_numeric(df["close"], errors="coerce")

    # Remove invalid closing prices
    df = df.dropna(subset=["close"])
    df = df[df["close"] > 0].copy()

    print("Calculating financial features...")

    # ======================================
    # 1. DAILY RETURNS
    # ======================================

    df["daily_return"] = df["close"].pct_change()

    # ======================================
    # 2. LOG RETURNS
    # ======================================

    df["log_return"] = np.log(
        df["close"] / df["close"].shift(1)
    )

    # ======================================
    # 3. ROLLING VOLATILITY
    # ======================================

    df["volatility_20"] = (
        df["daily_return"]
        .rolling(window=20)
        .std()
        * np.sqrt(252)
    )

    # ======================================
    # 4. MOMENTUM
    # ======================================

    df["momentum_20"] = (
        df["close"] / df["close"].shift(20) - 1
    )

    # ======================================
    # 5. MOVING AVERAGES
    # ======================================

    df["sma_20"] = df["close"].rolling(window=20).mean()

    df["sma_50"] = df["close"].rolling(window=50).mean()

    # Price relative to short-term moving average
    df["price_sma20_ratio"] = (
        df["close"] / df["sma_20"] - 1
    )

    # ======================================
    # 6. RELATIVE STRENGTH INDEX
    # ======================================

    df["rsi_14"] = calculate_rsi(df["close"], 14)

    # ======================================
    # 7. VOLUME CHANGE (IF USEFUL)
    # ======================================

    if "volume" in df.columns:

        volume = pd.to_numeric(
            df["volume"], errors="coerce"
        )

        # Do not use an all-zero or constant volume column
        if volume.nunique(dropna=True) > 1:

            df["volume_change"] = volume.pct_change()

            print("volume feature included.")

        else:
            print("volume unavailable or uninformative. Skipping.")

    # ======================================
    # REMOVE INITIAL MISSING VALUES
    # ======================================

    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    df.dropna(inplace=True)

    # ======================================
    # SAVE PROCESSED DATA
    # ======================================

    os.makedirs(
        os.path.dirname(OUTPUT_PATH),
        exist_ok=True
    )

    df.to_csv(OUTPUT_PATH, index=False)

    # ======================================
    # DISPLAY RESULTS
    # ======================================

    print("\nFeature engineering completed!")

    print("\nTotal records:", len(df))

    print("\nAvailable features:")
    print(df.columns.tolist())

    print("\nFeature statistics:")
    print(
        df[
            [
                "daily_return",
                "log_return",
                "volatility_20",
                "momentum_20",
                "sma_20",
                "sma_50",
                "rsi_14"
            ]
        ].describe()
    )

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nProcessed dataset saved at:", OUTPUT_PATH)


if __name__ == "__main__":
    create_features()
