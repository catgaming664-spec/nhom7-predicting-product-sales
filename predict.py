"""Predict weekly sales from a TV3-featured product-week CSV.
Example: python predict.py --input data/processed/tv3/tv3_test.csv --output report/predictions.csv
"""
from __future__ import annotations
import argparse
from pathlib import Path
import joblib
import pandas as pd
ROOT=Path(__file__).resolve().parent
DEFAULT_MODEL=ROOT/"models"/"best_model.pkl"
def predict_csv(input_path:Path,output_path:Path,model_path:Path=DEFAULT_MODEL)->Path:
    if not model_path.is_file(): raise FileNotFoundError(f"Model not found: {model_path}")
    if not input_path.is_file(): raise FileNotFoundError(f"Feature CSV not found: {input_path}")
    model=joblib.load(model_path); frame=pd.read_csv(input_path,dtype={"stockcode":str})
    expected=list(getattr(model,"feature_names_in_",[]))
    if not expected: raise ValueError("Saved model does not expose expected feature names; retrain it from the connected TV3 pipeline.")
    missing=[c for c in expected if c not in frame.columns]
    if missing: raise ValueError(f"Input lacks required TV3 feature columns: {missing}")
    predictions=model.predict(frame.reindex(columns=expected))
    identifiers=[c for c in ("stockcode","week_start") if c in frame.columns]
    output=frame[identifiers].copy() if identifiers else pd.DataFrame(index=frame.index)
    output["predicted_sales"]=predictions
    output_path=Path(output_path).resolve(); output_path.parent.mkdir(parents=True,exist_ok=True); output.to_csv(output_path,index=False,encoding="utf-8-sig")
    return output_path
def main():
    parser=argparse.ArgumentParser(description="Predict sales from TV3 product-week features.")
    parser.add_argument("--input",required=True,type=Path,help="TV3 feature CSV (for example tv3_test.csv)")
    parser.add_argument("--output",required=True,type=Path,help="Output prediction CSV")
    parser.add_argument("--model",type=Path,default=DEFAULT_MODEL,help="Saved pipeline model")
    args=parser.parse_args(); print("Predictions saved to:",predict_csv(args.input,args.output,args.model))
if __name__=="__main__": main()
