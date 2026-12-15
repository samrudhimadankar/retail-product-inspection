# Single-product retail identification

The dashboard identifies the strongest product candidate and displays its YOLO segmentation. Use a photo of one visible product. Predictions use the six original PKU-GoodsAD category labels.

## Files

    dashboard.py      Streamlit interface
    identify.py       Command-line interface
    segmentation.py   Shared YOLO inference
    requirements.txt  Python dependencies
    weights/best.pt   Local trained retail checkpoint
    results/          Created by the command-line tool

## Install and launch

Run from the repository root in PowerShell with Python 3.11–3.13:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
```

Open http://localhost:8501. Supply the project's trained YOLO11n-seg checkpoint at `weights/best.pt`, or set `RETAIL_MODEL_WEIGHTS` to its local path before launch. The checkpoint is distributed separately and the generic pretrained weights use a different category set.

## Dataset

[PKU-GoodsAD official download](https://github.com/jianzhang96/GoodsAD#download). The dataset is optional for inference. The dashboard reports a category and detector score. Defect assessment is outside this app's scope.
