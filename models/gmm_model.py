
import os
import pandas as pd
import numpy as np
import joblib

from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


# --------------------------------
# 1. File paths
# --------------------------------

DATA_PATH = "data/processed/processed_data.csv"
MODEL_DIR = "saved_models"

os.makedirs(MODEL_DIR, exist_ok=True)


# --------------------------------
# 2. Select ML features
# --------------------------------

FEATURES = [
    "daily_return",
    "volatility_20",
    "momentum_20",
    "price_sma20_ratio",
    "rsi_14"
]


# --------------------------------
# 3. Load data
# --------------------------------

def load_data():

    print("Loading processed NIFTY 50 data...")

    df = pd.read_csv(DATA_PATH)

    df.columns = df.columns.str.strip().str.lower()

    missing = [col for col in FEATURES if col not in df.columns]

    if missing:
        raise ValueError(f"Missing features: {missing}")

    df[FEATURES] = df[FEATURES].replace(
        [np.inf, -np.inf], np.nan
    )

    df = df.dropna(subset=FEATURES).reset_index(drop=True)

    print("Dataset shape:", df.shape)

    return df


# --------------------------------
# 4. Train GMM
# --------------------------------

def train_gmm(df):

    X = df[FEATURES]

    # Chronological 80:20 split
    split_index = int(len(df) * 0.8)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    # Scale using training data only
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Create Gaussian Mixture Model
    model = GaussianMixture(
        n_components=4,
        covariance_type="full",
        random_state=42,
        n_init=5,
        reg_covar=1e-5,
        max_iter=300
    )

    print("\nTraining Gaussian Mixture Model...")

    model.fit(X_train_scaled)

    # Predict cluster assignments
    train_labels = model.predict(X_train_scaled)
    test_labels = model.predict(X_test_scaled)

    # Calculate probabilities
    train_probabilities = model.predict_proba(X_train_scaled)
    test_probabilities = model.predict_proba(X_test_scaled)

    # Model evaluation
    bic = model.bic(X_train_scaled)
    aic = model.aic(X_train_scaled)

    score = silhouette_score(
        X_train_scaled,
        train_labels
    )

    print("\nGMM training completed!")

    print("Number of components:", model.n_components)
    print("Converged:", model.converged_)
    print("Iterations:", model.n_iter_)

    print("\nEvaluation metrics:")
    print("BIC:", round(bic, 2))
    print("AIC:", round(aic, 2))
    print("Silhouette score:", round(score, 4))

    return (
        model,
        scaler,
        train_labels,
        test_labels,
        train_probabilities,
        test_probabilities,
        split_index
    )


# --------------------------------
# 5. Analyse clusters
# --------------------------------

def analyse_clusters(
    df,
    train_labels,
    test_labels,
    train_probabilities,
    test_probabilities,
    split_index
):

    df["gmm_regime"] = -1

    df.loc[:split_index - 1, "gmm_regime"] = train_labels
    df.loc[split_index:, "gmm_regime"] = test_labels

    # Store probability of belonging to each component
    for i in range(4):

        column = f"gmm_probability_{i}"

        df[column] = np.nan

        df.loc[:split_index - 1, column] = (
            train_probabilities[:, i]
        )

        df.loc[split_index:, column] = (
            test_probabilities[:, i]
        )

    print("\nGMM cluster characteristics:\n")

    profile = df.groupby("gmm_regime")[FEATURES].mean()

    print(profile.round(4))

    print("\nObservations per cluster:")

    print(df["gmm_regime"].value_counts().sort_index())

    print("\nAverage membership probabilities:")

    print(
        df.groupby("gmm_regime")[
            [f"gmm_probability_{i}" for i in range(4)]
        ].mean().round(4)
    )

    return df


# --------------------------------
# 6. Save results
# --------------------------------

def save_results(model, scaler, df):

    joblib.dump(
        model,
        os.path.join(MODEL_DIR, "gmm_model.pkl")
    )

    joblib.dump(
        scaler,
        os.path.join(MODEL_DIR, "gmm_scaler.pkl")
    )

    df.to_csv(
        "data/processed/gmm_regimes.csv",
        index=False
    )

    print("\nGMM model, scaler and predictions saved!")


# --------------------------------
# 7. Main execution
# --------------------------------

def main():

    df = load_data()

    results = train_gmm(df)

    (
        model,
        scaler,
        train_labels,
        test_labels,
        train_probabilities,
        test_probabilities,
        split_index
    ) = results

    df = analyse_clusters(
        df,
        train_labels,
        test_labels,
        train_probabilities,
        test_probabilities,
        split_index
    )

    save_results(model, scaler, df)


if __name__ == "__main__":
    main()
