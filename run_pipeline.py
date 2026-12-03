"""Run the full sales project pipeline from EDA through final test evaluation."""
from pathlib import Path
from src.pipeline import run_eda,run_baselines,train_advanced,evaluate_final
from src.tv2_preprocess import run_preprocessing
from src.features import build_tv3_features

ROOT=Path(__file__).resolve().parent
RAW=ROOT/"data"/"raw"/"dataset.csv"
print("[1/6] EDA",flush=True); run_eda(ROOT)
print("[2/6] TV2 preprocessing",flush=True); run_preprocessing(RAW,ROOT/"data"/"processed")
print("[3/6] TV3 features",flush=True); build_tv3_features(ROOT/"data"/"processed"/"cleaned_lines.csv",ROOT/"data"/"processed"/"tv3")
print("[4/6] Baseline/basic models",flush=True); run_baselines(ROOT)
print("[5/6] Advanced models",flush=True); train_advanced(ROOT)
print("[6/6] Final test evaluation",flush=True); evaluate_final(ROOT)
print("Pipeline complete. See report/ and models/best_model.pkl",flush=True)
