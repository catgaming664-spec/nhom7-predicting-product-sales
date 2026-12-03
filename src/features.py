"""TV3 weekly features built from the cleaned TV2 transaction output."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

MODEL_FEATURES = [
    "year", "month", "quarter", "week_of_year", "trend_index",
    "is_year_end", "retail_peak_season_proxy",
    "avg_price_lag_1", "product_avg_price_hist", "product_active_weeks_hist",
    "transaction_count_lag_1", "unique_customers_lag_1", "price_change_vs_hist",
    "sales_lag_1", "sales_lag_2", "sales_lag_4",
    "sales_roll_mean_4", "sales_roll_mean_8", "sales_roll_std_4",
    "transaction_roll_mean_4", "customer_roll_mean_4", "market_activity_proxy_lag1",
]


def build_tv3_features(cleaned_lines_path: str | Path, out_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Create a complete product-week panel using TV2-cleaned lines and its time split."""
    cleaned_lines_path, out_dir = Path(cleaned_lines_path), Path(out_dir)
    if not cleaned_lines_path.is_file():
        raise FileNotFoundError(f"Run TV2 preprocessing first; missing {cleaned_lines_path}")
    df = pd.read_csv(cleaned_lines_path, dtype={"stockcode": str, "invoice": str})
    required = {"stockcode", "invoice", "description", "quantity", "invoicedate", "price", "customer_id", "country", "sales", "split"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"cleaned_lines.csv is missing columns: {sorted(missing)}")
    df["invoicedate"] = pd.to_datetime(df["invoicedate"], errors="coerce")
    for col in ("quantity", "price", "sales"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["stockcode", "invoicedate", "quantity", "price", "sales", "split"]).copy()
    df["week_start"] = df["invoicedate"].dt.to_period("W-SUN").dt.start_time

    split_counts = df.groupby("week_start")["split"].nunique()
    if (split_counts > 1).any():
        raise ValueError("A calendar week was assigned to more than one split in TV2 output.")
    validation_start = df.loc[df["split"].eq("validation"), "week_start"].min()
    test_start = df.loc[df["split"].eq("test"), "week_start"].min()
    if pd.isna(validation_start) or pd.isna(test_start) or validation_start >= test_start:
        raise ValueError("TV2 output must include ordered validation and test cutoffs.")

    weekly = df.groupby(["stockcode", "week_start"], as_index=False).agg(
        sales=("sales", "sum"),
        quantity=("quantity", "sum"),
        transaction_count=("invoice", "nunique"),
        active_days=("invoicedate", lambda s: s.dt.normalize().nunique()),
        avg_price=("price", "mean"),
        unique_customers=("customer_id", "nunique"),
    )
    desc = df.groupby("stockcode")["description"].agg(
        lambda s: s.dropna().astype(str).iloc[0] if s.notna().any() else ""
    ).rename("description")
    products = sorted(df["stockcode"].dropna().unique().tolist())
    weeks = pd.date_range(df["week_start"].min(), df["week_start"].max(), freq="W-MON")
    split_map = pd.DataFrame({"week_start": weeks})
    split_map["split"] = np.select(
        [split_map["week_start"] < validation_start, split_map["week_start"] < test_start],
        ["train", "validation"], default="test",
    )
    first_week = weekly.groupby("stockcode")["week_start"].min().rename("first_week")
    grid = pd.MultiIndex.from_product([products, weeks], names=["stockcode", "week_start"]).to_frame(index=False)
    grid = grid.merge(first_week.reset_index(), on="stockcode", how="left")
    grid = grid.loc[grid["week_start"] >= grid["first_week"]].drop(columns="first_week")
    panel = grid.merge(weekly, on=["stockcode", "week_start"], how="left", validate="one_to_one")
    panel = panel.merge(desc.reset_index(), on="stockcode", how="left", validate="many_to_one")
    panel = panel.merge(split_map, on="week_start", how="left", validate="many_to_one")
    panel = panel.sort_values(["stockcode", "week_start"]).reset_index(drop=True)
    for col in ["sales", "quantity", "transaction_count", "active_days", "unique_customers"]:
        panel[col] = panel[col].fillna(0)
    panel["description"] = panel["description"].fillna("")
    panel["description_length"] = panel["description"].str.len()
    if panel["split"].isna().any():
        raise ValueError("TV2 split labels do not cover every TV3 product-week date.")

    panel["year"] = panel["week_start"].dt.year
    panel["month"] = panel["week_start"].dt.month
    panel["quarter"] = panel["week_start"].dt.quarter
    panel["week_of_year"] = panel["week_start"].dt.isocalendar().week.astype(int)
    panel["is_year_end"] = panel["month"].isin([11, 12]).astype(int)
    panel["retail_peak_season_proxy"] = panel["is_year_end"]
    panel["trend_index"] = ((panel["week_start"] - panel["week_start"].min()).dt.days // 7).astype(int)

    g = panel.groupby("stockcode", sort=False)
    panel["avg_price_lag_1"] = g["avg_price"].shift(1)
    panel["transaction_count_lag_1"] = g["transaction_count"].shift(1)
    panel["unique_customers_lag_1"] = g["unique_customers"].shift(1)
    panel["product_avg_price_hist"] = g["avg_price"].transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
    panel["product_active_weeks_hist"] = g["sales"].transform(lambda s: s.gt(0).shift(1).fillna(False).astype(int).cumsum())
    panel["price_change_vs_hist"] = panel["avg_price_lag_1"] / panel["product_avg_price_hist"].replace(0, np.nan) - 1
    for lag in (1, 2, 4):
        panel[f"sales_lag_{lag}"] = g["sales"].shift(lag)
    past_sales = g["sales"].shift(1)
    for window in (4, 8):
        panel[f"sales_roll_mean_{window}"] = past_sales.groupby(panel["stockcode"], sort=False).transform(lambda s: s.rolling(window, min_periods=1).mean())
    panel["sales_roll_std_4"] = past_sales.groupby(panel["stockcode"], sort=False).transform(lambda s: s.rolling(4, min_periods=2).std())
    for source, target in [("transaction_count", "transaction_roll_mean_4"), ("unique_customers", "customer_roll_mean_4")]:
        past = g[source].shift(1)
        panel[target] = past.groupby(panel["stockcode"], sort=False).transform(lambda s: s.rolling(4, min_periods=1).mean())
    panel["market_activity_proxy_lag1"] = panel["transaction_count_lag_1"].fillna(0) + panel["unique_customers_lag_1"].fillna(0)

    model_table = panel[["stockcode", "week_start", "split", "sales"] + MODEL_FEATURES].copy()
    parts = {name: model_table.loc[model_table["split"] == name].copy() for name in ("train", "validation", "test")}
    if any(part.empty for part in parts.values()):
        raise ValueError("TV3 split produced an empty train, validation, or test table.")
    if not (parts["train"].week_start.max() < parts["validation"].week_start.min() < parts["test"].week_start.min()):
        raise ValueError("TV3 time splits overlap or are out of order.")

    out_dir.mkdir(parents=True, exist_ok=True)
    panel.to_csv(out_dir / "tv3_product_week_features.csv", index=False, encoding="utf-8-sig")
    model_table.to_csv(out_dir / "tv3_model_table.csv", index=False, encoding="utf-8-sig")
    for name, part in parts.items():
        part.to_csv(out_dir / f"tv3_{name}.csv", index=False, encoding="utf-8-sig")
    split_summary = pd.DataFrame([{"split": name, "rows": len(part), "from": part.week_start.min(), "to": part.week_start.max(), "weeks": part.week_start.nunique()} for name, part in parts.items()])
    split_summary.to_csv(out_dir / "tv3_split_summary.csv", index=False, encoding="utf-8-sig")
    dictionary = pd.DataFrame([{"feature": c, "role": "predictor", "source": "known calendar or lagged product-week history"} for c in MODEL_FEATURES] + [{"feature": "sales", "role": "target", "source": "weekly sum of cleaned transaction sales"}])
    dictionary.to_csv(out_dir / "tv3_feature_dictionary.csv", index=False, encoding="utf-8-sig")
    summary = pd.DataFrame([
        {"metric": "tv2_cleaned_line_rows", "value": len(df)},
        {"metric": "active_stockcode_week_rows", "value": len(weekly)},
        {"metric": "tv3_product_week_panel_rows", "value": len(panel)},
        {"metric": "products", "value": len(products)},
        {"metric": "weeks", "value": len(weeks)},
        {"metric": "features", "value": len(MODEL_FEATURES)},
    ])
    summary.to_csv(out_dir / "tv3_summary.csv", index=False, encoding="utf-8-sig")
    return {"panel": panel, "model_table": model_table, **parts, "summary": summary, "split_summary": split_summary}
