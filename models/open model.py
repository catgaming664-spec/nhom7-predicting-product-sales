
import joblib
import pandas as pd

model = joblib.load("best_model.pkl")

# Lấy Random Forest
rf = model.named_steps["model"]

# 1. Số lượng cây
print("Number of trees:", len(rf.estimators_))

# 2. Tham số model
print("\nModel parameters:")
print(rf.get_params())

# 3. Feature Importance
if hasattr(rf, "feature_importances_"):
    importances = rf.feature_importances_

    if hasattr(model, "feature_names_in_"):
        features = model.feature_names_in_
    else:
        features = [f"Feature_{i}" for i in range(len(importances))]

    importance_df = pd.DataFrame({
        "Feature": features,
        "Importance": importances
    })

    importance_df = importance_df.sort_values(
        by="Importance", ascending=False
    )

    print("\nFeature Importance:")
    print(importance_df.to_string(index=False))

# 4. Thông tin Imputer
imputer = model.named_steps["imputer"]

print("\nImputer strategy:", imputer.strategy)
print("Imputer statistics:", imputer.statistics_)
