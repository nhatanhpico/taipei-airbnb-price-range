import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Shared by notebook 02 and validate_predictions.py, so all Models are scored the same way
def evaluate(y_true, y_pred):                   # y_true, y_pred are log prices
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    mae_twd = float(np.mean(np.abs(np.exp(y_pred) - np.exp(y_true))))     # Back to TWD
    print("=> RMSE =", round(rmse, 4), "/ MAE =", round(mae, 4), "/ R2 =", round(r2, 4), "/ MAE (TWD) =", round(mae_twd))
    return {"RMSE": rmse, "MAE": mae, "R2": r2, "MAE (TWD)": mae_twd}


# 80% Price Range: low, high are the predicted bounds in log price
def evaluate_interval(y_true, low, high):
    y_true, low, high = np.asarray(y_true), np.asarray(low), np.asarray(high)    # Series with different index would not line up
    if np.any(low > high):                                                  # Two separate Quantile Models can cross
        print("=> Crossed Ranges =", int(np.sum(low > high)))
    low, high = np.minimum(low, high), np.maximum(low, high)               # Swap crossed bounds, otherwise Width goes negative
    coverage = float(np.mean((y_true >= low) & (y_true <= high)))          # Target is 0.8
    width_twd = float(np.mean(np.exp(high) - np.exp(low)))                  # Average Width of the range in TWD
    print("=> Coverage =", round(coverage, 3), "/ Width (TWD) =", round(width_twd))
    return {"Coverage": coverage, "Width (TWD)": width_twd}


# Coverage and Width for each Group (District or Price Level)
def interval_by_group(y_true, low, high, groups):
    y_true, low, high = np.asarray(y_true), np.asarray(low), np.asarray(high)
    low, high = np.minimum(low, high), np.maximum(low, high)
    d = pd.DataFrame({"group": pd.Categorical(groups),                     # Keeps Low/Mid/High order, plain strings would sort High/Low/Mid
                      "inside": (y_true >= low) & (y_true <= high), "width": np.exp(high) - np.exp(low)})
    g = d.groupby("group", observed=True)
    return pd.DataFrame({"Listings": g.size(), "Coverage": g["inside"].mean(), "Width (TWD)": g["width"].mean()})
