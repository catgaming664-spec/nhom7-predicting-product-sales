# Predicting Product Sales

## One-command run

From the project root in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python run_pipeline.py
```

The pipeline runs all six parts in order: raw-data EDA, TV2 cleaning/split, TV3 product-week features, baseline/basic models, advanced model selection, and final test evaluation. Put the source CSV at `data/raw/dataset.csv` first.

## Notebook workflow

Run `01_eda.ipynb`, `02_preprocess.ipynb`, `03_feature_engineering_TV3_FULL.ipynb`, `04_baseline_models.ipynb`, `05_advanced_models.ipynb`, then `06_evaluation.ipynb`. Each notebook calls the same code used by `run_pipeline.py`.

Part 3 consumes `data/processed/cleaned_lines.csv` and its time split from Part 2. Parts 4-6 all use `data/processed/tv3/` so model comparisons share the same features and split. Validation selects the model; test is reserved for final reporting.

## Predict

The saved pipeline is `models/best_model.pkl`. `predict.py` expects a TV3-featured product-week CSV, not raw transactions:

```powershell
python predict.py --input data/processed/tv3/tv3_test.csv --output report/predictions.csv
```

Reports and plots are written under `report/`. The canonical TV3 datasets are under `data/processed/tv3/`; older TV3 files in other folders are retained as legacy artifacts and are not read by this pipeline.


# ML Project

## Project Structure

```text
ML_Project/
├── data/
│   ├── raw/             # Dữ liệu gốc
│   └── processed/       # Dữ liệu đã tiền xử lý
│   
├── models/              # Các mô hình đã huấn luyện
├── notebooks/           # Dữ liệu gốc
│   ├── 01_eda.ipynb             
│   ├── 02_preprocess 
│   ├── 03_feature_engineering_TV3_FULL.ipynb 
│   ├── 04_baseline_models.ipynb 
│   ├── 05_advanced_models.ipynb 
│   └── 06_evaluation.ipynb
├── src/                 # Source code Python
│   ├── 03_feature_engineering_TV3_FULL.py            
│   ├── tv2_preprocess.py 
│   ├──    scratch_models.py
│   ├── features.py  
│   ├── metrics.py  
│   └── pipeline.py 
├── results/
│   ├── reports/         # Báo cáo kết quả
│   └── visualizations/  # Biểu đồ trực quan hóa
└── README.md
```

