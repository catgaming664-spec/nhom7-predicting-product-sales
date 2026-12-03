"""Shared functions for the six-stage sales prediction workflow."""
from __future__ import annotations
from pathlib import Path
import warnings
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .features import MODEL_FEATURES, build_tv3_features
from .metrics import regression_metrics
from .scratch_models import (expanding_window_splits, Preprocessor, BaselineMean, BaselineMedian,
    LinearRegressionScratch, RidgeScratch, LassoScratch, DecisionTreeScratch,
    RandomForestScratch, GradientBoostingScratch, ModelPipeline, random_search)
from .tv2_preprocess import run_preprocessing


def resolve_root(root=None):
    if root is not None:
        return Path(root).resolve()
    here=Path.cwd().resolve()
    if here.name=="notebooks": return here.parent
    nested=here/"nhom7-predicting-product-sales-main"
    if not (here/"requirements.txt").exists() and (nested/"requirements.txt").exists(): return nested
    return here


def run_eda(root=None):
    root=resolve_root(root); raw_path=root/"data"/"raw"/"dataset.csv"; report=root/"report"; report.mkdir(parents=True,exist_ok=True)
    if not raw_path.is_file(): raise FileNotFoundError(raw_path)
    try: raw=pd.read_csv(raw_path,encoding="cp1252")
    except UnicodeDecodeError: raw=pd.read_csv(raw_path,encoding="latin1")
    raw.columns=raw.columns.astype(str).str.strip().str.lower().str.replace(r"[^0-9a-z]+","_",regex=True).str.strip("_")
    quality=pd.DataFrame({"dtype":raw.dtypes.astype(str),"missing":raw.isna().sum(),"missing_pct":(raw.isna().mean()*100).round(2),"unique":raw.nunique(dropna=True)})
    quality.to_csv(report/"eda_data_quality.csv",encoding="utf-8-sig")
    print(f"Raw data: {raw.shape[0]:,} rows x {raw.shape[1]} columns; duplicates={raw.duplicated().sum():,}")
    if {"quantity","price"}.issubset(raw.columns):
        q=pd.to_numeric(raw.quantity,errors="coerce"); p=pd.to_numeric(raw.price,errors="coerce"); sales=q*p
        fig,ax=plt.subplots(figsize=(8,4)); vals=sales.dropna(); ax.hist(vals.clip(vals.quantile(.01),vals.quantile(.99)),bins=60); ax.set(title="Transaction sales distribution",xlabel="quantity x price",ylabel="rows"); fig.tight_layout(); fig.savefig(report/"eda_sales_distribution.png",dpi=150); plt.close(fig)
    if "invoicedate" in raw.columns and {"quantity","price"}.issubset(raw.columns):
        dates=pd.to_datetime(raw.invoicedate,errors="coerce",dayfirst=False); monthly=(pd.DataFrame({"month":dates.dt.to_period("M").astype(str),"sales":pd.to_numeric(raw.quantity,errors="coerce")*pd.to_numeric(raw.price,errors="coerce")}).dropna().groupby("month").sales.sum())
        fig,ax=plt.subplots(figsize=(10,4)); monthly.plot(ax=ax); ax.set(title="Monthly transaction sales",xlabel="month",ylabel="sales"); fig.tight_layout(); fig.savefig(report/"eda_monthly_sales.png",dpi=150); plt.close(fig)
    return quality


def time_splits(frame,n_splits=3):
    weeks=np.array(sorted(pd.to_datetime(frame.week_start).dropna().unique()))
    if len(weeks)<n_splits+1: raise ValueError(f"Need at least {n_splits+1} train weeks for time CV; got {len(weeks)}")
    result=[]
    dates=pd.to_datetime(frame.week_start)
    for tr,va in expanding_window_splits(len(weeks),n_splits):
        tr_weeks=set(weeks[tr]); va_weeks=set(weeks[va])
        result.append((np.flatnonzero(dates.isin(tr_weeks).to_numpy()),np.flatnonzero(dates.isin(va_weeks).to_numpy())))
    return result


def load_tv3(root=None):
    root=resolve_root(root); data=root/"data"/"processed"/"tv3"
    parts={name:pd.read_csv(data/f"tv3_{name}.csv",dtype={"stockcode":str},parse_dates=["week_start"]) for name in ("train","validation","test")}
    for name,df in parts.items():
        missing=set(MODEL_FEATURES+["sales","week_start","split"])-set(df.columns)
        if missing: raise ValueError(f"tv3_{name}.csv missing columns: {sorted(missing)}")
    if parts["train"].week_start.max()>=parts["validation"].week_start.min() or parts["validation"].week_start.max()>=parts["test"].week_start.min(): raise ValueError("Train/validation/test weeks overlap")
    return root,parts


def make_pipeline(estimator, scale=False):
    """Gói bước điền giá trị thiếu (median) + mô hình, tự viết, không dùng sklearn."""
    return ModelPipeline(estimator,scale=scale)


def run_baselines(root=None):
    """Phần 4: các mô hình cơ bản TỰ VIẾT bằng numpy (xem src/scratch_models.py), không dùng sklearn."""
    root,parts=load_tv3(root); train,valid=parts["train"],parts["validation"]
    X_train=train[MODEL_FEATURES].to_numpy(float); y_train=train.sales.to_numpy(float)
    X_val=valid[MODEL_FEATURES].to_numpy(float); y_val=valid.sales.to_numpy(float)
    specs={
        "Baseline Mean":lambda:BaselineMean(),
        "Baseline Median":lambda:BaselineMedian(),
        "Linear Regression":lambda:LinearRegressionScratch(),
        "Ridge":lambda:RidgeScratch(alpha=1.0),
        "Lasso":lambda:LassoScratch(alpha=0.01,max_iter=5000,tol=1e-6),
        "Decision Tree":lambda:DecisionTreeScratch(max_depth=12,min_samples_split=10,min_samples_leaf=5),
    }
    splits=time_splits(train,n_splits=3); rows=[]
    for name,make in specs.items():
        scale=(name=="Lasso"); fold=[]
        for tr,va in splits:
            pre=Preprocessor(scale).fit(X_train[tr]); model=make().fit(pre.transform(X_train[tr]),y_train[tr])
            fold.append(regression_metrics(y_train[va],model.predict(pre.transform(X_train[va]))))
        pre=Preprocessor(scale).fit(X_train); model=make().fit(pre.transform(X_train),y_train)
        val_metrics=regression_metrics(y_val,model.predict(pre.transform(X_val)))
        rows.append({"model":name,**{f"CV_{k}":float(np.mean([m[k] for m in fold])) for k in ("MSE","MAE","RMSE","R2")},**{f"Validation_{k}":v for k,v in val_metrics.items()}})
        print(f"Baseline/basic {name}: validation RMSE={val_metrics['RMSE']:.3f}",flush=True)
    result=pd.DataFrame(rows).sort_values("Validation_RMSE").reset_index(drop=True)
    out=root/"report"/"results_basic.csv"; out.parent.mkdir(parents=True,exist_ok=True); result.to_csv(out,index=False,encoding="utf-8-sig")
    return result


def train_advanced(root=None):
    """Phần 5: Random Forest và Gradient Boosting TỰ VIẾT, tìm tham số bằng random search tự viết."""
    root,parts=load_tv3(root); train,valid=parts["train"],parts["validation"]
    X_train=train[MODEL_FEATURES].to_numpy(float); y_train=train.sales.to_numpy(float)
    X_val=valid[MODEL_FEATURES].to_numpy(float); y_val=valid.sales.to_numpy(float)
    folds=time_splits(train,n_splits=2)
    searches={
        "Random Forest":(lambda **p:make_pipeline(RandomForestScratch(random_state=42,**p)),{"n_estimators":[60,100],"max_depth":[10,14],"min_samples_leaf":[2,5]}),
        "Hist Gradient Boosting":(lambda **p:make_pipeline(GradientBoostingScratch(random_state=42,l2_regularization=1.0,**p)),{"max_iter":[100,160],"learning_rate":[0.05,0.1],"max_leaf_nodes":[15,31]}),
    }
    trained=[]; rows=[]
    for name,(factory,grid) in searches.items():
        print(f"Tuning {name}...",flush=True)
        candidate,best_params,cv_rmse=random_search(factory,grid,folds,X_train,y_train,n_iter=2,random_state=42)
        val=regression_metrics(y_val,candidate.predict(X_val))
        trained.append((name,candidate,val["RMSE"]))
        rows.append({"model":name,"CV_RMSE":cv_rmse,"Validation_MSE":val["MSE"],"Validation_MAE":val["MAE"],"Validation_RMSE":val["RMSE"],"Validation_R2":val["R2"],"best_params":str(best_params)})
        print(f"Advanced {name}: CV RMSE={cv_rmse:.3f}; validation RMSE={val['RMSE']:.3f}",flush=True)
    results=pd.DataFrame(rows).sort_values("Validation_RMSE").reset_index(drop=True)
    report=root/"report"; report.mkdir(parents=True,exist_ok=True); results.to_csv(report/"advanced_results.csv",index=False,encoding="utf-8-sig")
    best_name,best_model,best_rmse=min(trained,key=lambda x:x[2])
    model_path=root/"models"/"best_model.pkl"; model_path.parent.mkdir(parents=True,exist_ok=True); joblib.dump(best_model,model_path)
    (report/"selected_model.txt").write_text(f"Selected on validation RMSE: {best_name}\nValidation RMSE: {best_rmse:.8f}\nModel path: {model_path}\n",encoding="utf-8")
    print("Selected:",best_name,"->",model_path,flush=True)
    return results,best_model


def evaluate_final(root=None):
    root,parts=load_tv3(root); model_path=root/"models"/"best_model.pkl"
    if not model_path.is_file(): raise FileNotFoundError(f"Run advanced modeling first: {model_path}")
    model=joblib.load(model_path); valid,test=parts["validation"],parts["test"]
    missing=[c for c in MODEL_FEATURES if c not in test.columns]
    if missing: raise ValueError(f"Test data misses features: {missing}")
    val_pred=model.predict(valid[MODEL_FEATURES]); test_pred=model.predict(test[MODEL_FEATURES])
    metrics=pd.DataFrame([{"model":type(model.named_steps['model']).__name__,"split":"validation","n_rows":len(valid),**regression_metrics(valid.sales,val_pred)},{"model":type(model.named_steps['model']).__name__,"split":"test","n_rows":len(test),**regression_metrics(test.sales,test_pred)}])
    report=root/"report"; report.mkdir(parents=True,exist_ok=True); metrics.to_csv(report/"final_model_metrics.csv",index=False,encoding="utf-8-sig")
    pred=pd.DataFrame({"stockcode":test.stockcode,"week_start":test.week_start,"actual_sales":test.sales,"predicted_sales":test_pred}); pred["residual"]=pred.actual_sales-pred.predicted_sales; pred.to_csv(report/"test_predictions.csv",index=False,encoding="utf-8-sig")
    basic=pd.read_csv(report/"results_basic.csv"); advanced=pd.read_csv(report/"advanced_results.csv")
    basic=basic.assign(model_family="baseline/basic"); advanced=advanced.assign(model_family="advanced")
    comparison=pd.concat([basic,advanced],ignore_index=True,sort=False).sort_values("Validation_RMSE").reset_index(drop=True)
    comparison["Test_RMSE_final_model_only"]=np.nan
    selected=comparison.model.astype(str).isin([str(advanced.sort_values("Validation_RMSE").iloc[0].model)])
    comparison.loc[selected,"Test_RMSE_final_model_only"]=float(metrics.loc[metrics.split.eq("test"),"RMSE"].iloc[0])
    comparison.to_csv(report/"model_comparison.csv",index=False,encoding="utf-8-sig")
    fig,ax=plt.subplots(figsize=(7,6)); ax.scatter(test.sales,test_pred,alpha=.3,s=14); low=float(min(test.sales.min(),np.min(test_pred))); high=float(max(test.sales.max(),np.max(test_pred))); ax.plot([low,high],[low,high],"r--",linewidth=1); ax.set(xlabel="Actual sales",ylabel="Predicted sales",title="Actual vs Predicted (Test)"); fig.tight_layout(); fig.savefig(report/"actual_vs_predicted_test.png",dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5)); ax.scatter(test_pred,pred.residual,alpha=.3,s=14); ax.axhline(0,color="red",linestyle="--",linewidth=1); ax.set(xlabel="Predicted sales",ylabel="Residual (actual - predicted)",title="Residual Plot (Test)"); fig.tight_layout(); fig.savefig(report/"residual_plot_test.png",dpi=160); plt.close(fig)
    print(metrics.to_string(index=False)); print("Saved final reports to",report,flush=True)
    return {"metrics":metrics,"comparison":comparison,"predictions":pred}
