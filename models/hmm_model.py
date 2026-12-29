import os
import warnings

import joblib
import numpy as np
import pandas as pd

from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler
from scipy.special import logsumexp

# --------------------------------------------------
# 1. Load processed dataset
# --------------------------------------------------

DATA_PATH = "data/processed/processed_data.csv"

df = pd.read_csv(DATA_PATH)

features = [
    "daily_return",
    "volatility_20",
    "momentum_20",
    "price_sma20_ratio",
    "rsi_14"
]

# Identify the date column
date_column = None

for col in ["date", "datetime", "Date", "Datetime"]:
    if col in df.columns:
        date_column = col
        break

if date_column:
    df[date_column] = pd.to_datetime(df[date_column])
    df = df.sort_values(date_column).reset_index(drop=True)

# Keep only rows with valid model features
df = df.dropna(subset=features).reset_index(drop=True)

X = df[features].values

print("Dataset shape:", df.shape)

# --------------------------------------------------
# 2. Chronological train-test split
# --------------------------------------------------

split_index = int(len(X) * 0.80)

X_train = X[:split_index]
X_test = X[split_index:]

print("Training observations:", len(X_train))
print("Testing observations:", len(X_test))

# --------------------------------------------------
# 3. Scale features
# --------------------------------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Combine them in chronological order for filtering later
X_scaled = np.vstack((X_train_scaled, X_test_scaled))

# --------------------------------------------------
# 4. Train Gaussian Hidden Markov Model
# --------------------------------------------------

print("\nTraining Hidden Markov Model...")

hmm_model = GaussianHMM(
    n_components=4,
    covariance_type="full",
    n_iter=200,
    tol=0.01,
    min_covar=0.001,
    random_state=42,
    verbose=True
)

with warnings.catch_warnings(record=True) as caught_warnings:
    warnings.simplefilter("always")
    hmm_model.fit(X_train_scaled)

print("\nHMM training completed!")
print("Converged:", hmm_model.monitor_.converged)
print("Iterations:", hmm_model.monitor_.iter)
print("Training log likelihood:", hmm_model.score(X_train_scaled))

for warning in caught_warnings:
    print("Warning:", warning.message)

# --------------------------------------------------
# 5. Calculate filtered probabilities
# --------------------------------------------------

def calculate_filtered_probabilities(model, observations):
    """
    Calculate the probability of each hidden state
    using only observations available up to that day.
    """

    log_emissions = model._compute_log_likelihood(observations)

    n_observations = len(observations)
    n_states = model.n_components

    filtered_probabilities = np.zeros((n_observations, n_states))

    # First observation
    log_alpha = (
        np.log(np.maximum(model.startprob_, 1e-300))
        + log_emissions[0]
    )

    log_alpha -= logsumexp(log_alpha)

    filtered_probabilities[0] = np.exp(log_alpha)

    # Remaining observations
    for t in range(1, n_observations):

        log_alpha = (
            logsumexp(
                log_alpha[:, np.newaxis]
                + np.log(np.maximum(model.transmat_, 1e-300)),
                axis=0
            )
            + log_emissions[t]
        )

        log_alpha -= logsumexp(log_alpha)

        filtered_probabilities[t] = np.exp(log_alpha)

    return filtered_probabilities

probabilities = calculate_filtered_probabilities(
    hmm_model,
    X_scaled
)

# Most likely state according to filtered probabilities
predicted_states = np.argmax(probabilities, axis=1)

# --------------------------------------------------
# 6. Understand and name hidden states
# --------------------------------------------------

# Convert model means back to original feature scale
state_means = scaler.inverse_transform(hmm_model.means_)

state_profiles = pd.DataFrame(
    state_means,
    columns=features
)

state_profiles.index.name = "hmm_state"

print("\nHidden state characteristics:")
print(state_profiles.round(4))

# Identify the state with highest average volatility
high_volatility_state = state_profiles["volatility_20"].idxmax()

# Among remaining states, identify bullish and bearish
remaining_states = [
    state for state in range(4)
    if state != high_volatility_state
]

bullish_state = state_profiles.loc[
    remaining_states, "daily_return"
].idxmax()

bearish_state = state_profiles.loc[
    remaining_states, "daily_return"
].idxmin()

sideways_state = [
    state for state in remaining_states
    if state not in [bullish_state, bearish_state]
][0]

state_names = {
    bullish_state: "Bullish",
    bearish_state: "Bearish",
    sideways_state: "Sideways",
    high_volatility_state: "High Volatility"
}

print("\nState interpretation:")
for state, name in state_names.items():
    print(f"State {state}: {name}")

# --------------------------------------------------
# 7. Create output dataset
# --------------------------------------------------

df["hmm_state"] = predicted_states

df["hmm_regime"] = [
    state_names[state] for state in predicted_states
]

for state in range(4):
    df[f"hmm_probability_{state}"] = probabilities[:, state]

os.makedirs("data/processed", exist_ok=True)
os.makedirs("saved_models", exist_ok=True)

df.to_csv(
    "data/processed/hmm_regimes.csv",
    index=False
)

# Save model, scaler and state interpretation together
joblib.dump(
    {
        "model": hmm_model,
        "scaler": scaler,
        "features": features,
        "state_names": state_names
    },
    "saved_models/hmm_model.pkl"
)

print("\nHMM model and predictions saved!")

# --------------------------------------------------
# 8. Display transition matrix
# --------------------------------------------------

transition_matrix = pd.DataFrame(
    hmm_model.transmat_,
    index=[f"State {i}" for i in range(4)],
    columns=[f"State {i}" for i in range(4)]
)

print("\nHMM Transition Probability Matrix:")
print(transition_matrix.round(4))

print("\nNumber of observations in each state:")
print(df["hmm_regime"].value_counts())

print("\nAverage filtered probabilities:")
print(
    df.groupby("hmm_regime")[
        [f"hmm_probability_{i}" for i in range(4)]
    ].mean().round(4)
)