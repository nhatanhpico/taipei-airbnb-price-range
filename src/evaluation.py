import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Shared by every notebook, so all Models are scored the same way
def evaluate(y_true, y_pred):                   # y_true, y_pred are log prices
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    mae_twd = float(np.mean(np.abs(np.exp(y_pred) - np.exp(y_true))))     # Back to TWD
    print("=> RMSE =", round(rmse, 4), "/ MAE =", round(mae, 4), "/ R2 =", round(r2, 4), "/ MAE (TWD) =", round(mae_twd))
    return {"RMSE": rmse, "MAE": mae, "R2": r2, "MAE (TWD)": mae_twd}
