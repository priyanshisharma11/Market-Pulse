
import os
import pandas as pd
import numpy as np
import joblib

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# --------------------------------
# 1. File paths
# --------------------------------

DATA_PATH = "data/processed/processed_data.csv"
MODEL_DIR = "saved_models"

os.makedirs(MODEL_DIR, exist_ok=True)

# --------------------------------
# 2. Features for clustering
# --------------------------------

FEATURES = [
    "daily_return",
    "volatility_20",
    "momentum_20",
    "price_sma20_ratio",
    "rsi_14"
]

# --------------------------------
# 3. Load and prepare data
# --------------------------------

def load_data():

    print("Loading processed NIFTY 50 data...")

    df = pd.read_csv(DATA_PATH)

    df.columns = df.columns.str.strip().str.lower()

    missing = [col for col in FEATURES if col not in df.columns]

    if missing:
        raise ValueError(
            f"Missing required features: {missing}\n"
            f"Available columns: {df.columns.tolist()}"
        )

    df[FEATURES] = df[FEATURES].replace(
        [np.inf, -np.inf], np.nan
    )

    df = df.dropna(subset=FEATURES).reset_index(drop=True)

    print("Dataset shape:", df.shape)

    return df

# --------------------------------
# 4. Train K-Means
# --------------------------------

def train_kmeans(df):

    X = df[FEATURES]

    # Chronological 80:20 split
    split_index = int(len(df) * 0.8)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    # Scale using training data only
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Create model
    model = KMeans(
        n_clusters=4,
        random_state=42,
        n_init=10
    )

    print("\nTraining K-Means model...")

    model.fit(X_train_scaled)

    # Predict regimes
    train_labels = model.predict(X_train_scaled)
    test_labels = model.predict(X_test_scaled)

    # Evaluate training clusters
    score = silhouette_score(
        X_train_scaled,
        train_labels
    )

    print("\nModel training completed!")
    print("Number of clusters:", model.n_clusters)
    print("Training silhouette score:", round(score, 4))

    return model, scaler, train_labels, test_labels, split_index

# --------------------------------
# 5. Analyse clusters
# --------------------------------

def analyse_clusters(df, train_labels, test_labels, split_index):

    df["regime"] = -1

    df.loc[:split_index - 1, "regime"] = train_labels

    df.loc[split_index:, "regime"] = test_labels

    print("\nCluster characteristics:\n")

    profile = df.groupby("regime")[FEATURES].mean()

    print(profile.round(4))

    print("\nNumber of observations in each cluster:")

    print(df["regime"].value_counts().sort_index())

    return df, profile

# --------------------------------
# 6. Save model and results
# --------------------------------

def save_results(model, scaler, df):

    joblib.dump(
        model,
        os.path.join(MODEL_DIR, "kmeans_model.pkl")
    )

    joblib.dump(
        scaler,
        os.path.join(MODEL_DIR, "kmeans_scaler.pkl")
    )

    df.to_csv(
        "data/processed/kmeans_regimes.csv",
        index=False
    )

    print("\nModel, scaler and regime predictions saved!")

# --------------------------------
# 7. Main execution
# --------------------------------

def main():

    df = load_data()

    model, scaler, train_labels, test_labels, split_index = (
        train_kmeans(df)
    )

    df, profile = analyse_clusters(
        df,
        train_labels,
        test_labels,
        split_index
    )

    save_results(model, scaler, df)

if __name__ == "__main__":
    main()