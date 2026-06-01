from pathlib import Path
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)
from scipy.stats import spearmanr
from catboost import CatBoostRegressor


# ================================
# LOAD DATA
# ================================
ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = ROOT/"data/trust_training_data.csv"

df = pd.read_csv(DATA_FILE)

# ================================
# FEATURES AND TARGET
# ================================
feature_cols = [
    "max_damage_M$",
    "duration_damage_ge_400_M$",
    "time_integrated_M$hr",
    "time_to_peak_hr",
    "delay_escalation_hr",
]

target_col = "community_trust_score"

X = df[feature_cols]
y = df[target_col]

# ================================
# TRAIN / TEST SPLIT
# ================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=12
)

# ================================
# TRAIN MODEL
# ================================
model = CatBoostRegressor(
    iterations=1000,
    depth=4,
    learning_rate=0.009,
    loss_function="LogCosh",
    verbose=200
)

model.fit(X_train, y_train)

# ================================
# EVALUATE
# ================================
y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\n========== Model Performance ==========")
print(f"R²   : {r2:.4f}")
print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")

# Largest error
errors = np.abs(y_test - y_pred)
idx = np.argmax(errors)

print("\nLargest Error:")
print("True :", y_test.iloc[idx])
print("Pred :", y_pred[idx])

# Spearman rank correlation
corr, _ = spearmanr(y_test, y_pred)
print("\nSpearman rank correlation:", corr)

# Training R²
y_train_pred = model.predict(X_train)
print("Train R²:", r2_score(y_train, y_train_pred))

# Metrics for high-trust samples
mask_high = y_test > 0.4

if np.sum(mask_high) > 1:
    y_test_high = y_test[mask_high]
    y_pred_high = y_pred[mask_high]

    r2_high = r2_score(y_test_high, y_pred_high)
    rmse_high = np.sqrt(mean_squared_error(y_test_high, y_pred_high))

    print("\n=== Metrics for trust > 0.4 ===")
    print(f"R²   : {r2_high:.4f}")
    print(f"RMSE : {rmse_high:.4f}")
    print(f"Count: {len(y_test_high)}")

# ================================
# FEATURE IMPORTANCE
# ================================
importances = model.get_feature_importance()

for feature, importance in zip(feature_cols, importances):
    print(f"{feature}: {importance:.3f}")

# ================================
# SAVE MODEL
# ================================
MODEL_FILE = ROOT / "models" / "trust_surrogate.pkl"
Path(ROOT / "models").mkdir(parents=True, exist_ok=True)

joblib.dump(model, MODEL_FILE)

print("\nModel saved successfully.")

# ================================
# EXAMPLE INFERENCE
# ================================
sample = pd.DataFrame([{
    "max_damage_M$": 600,
    "duration_damage_ge_400_M$": 250,
    "time_integrated_M$hr": 80000,
    "time_to_peak_hr": 180,
    "delay_escalation_hr": 20
}])

predicted_trust = model.predict(sample)[0]

print(f"\nPredicted trust score: {predicted_trust:.3f}")