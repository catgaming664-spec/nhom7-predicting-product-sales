from pathlib import Path
from src.features import build_tv3_features
ROOT=Path(__file__).resolve().parents[1]
result=build_tv3_features(ROOT/"data"/"processed"/"cleaned_lines.csv",ROOT/"data"/"processed"/"tv3")
print(result["summary"].to_string(index=False))
print(result["split_summary"].to_string(index=False))
