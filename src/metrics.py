"""Regression metrics shared by model selection and final evaluation (tự viết, không dùng sklearn)."""
from __future__ import annotations
import numpy as np
from .scratch_models import mse as _mse, mae as _mae, r2 as _r2

def regression_metrics(y_true, y_pred) -> dict[str, float]:
    mse=_mse(y_true,y_pred)
    return {"MSE":mse,"MAE":_mae(y_true,y_pred),"RMSE":float(np.sqrt(mse)),"R2":_r2(y_true,y_pred)}
