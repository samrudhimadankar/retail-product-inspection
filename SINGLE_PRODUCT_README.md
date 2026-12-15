# Single product identification

Run the retail YOLO segmentation model on a photo containing one product. The script outputs the strongest candidate and saves an annotated photo. Categories are the original GoodsAD folder labels. A detector score is not a guarantee of correct identification or a defect decision.

## Folder layout

    identify.py
    requirements.txt
    weights/best.pt           # supply the trained retail checkpoint locally
    results/                  # created by inference
    dataset/                  # optional research data, not needed for inference

## Setup and run

From this directory in PowerShell:

    py -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe identify.py "C:\path\to\photo.jpg"

Use the trained retail checkpoint from the project, not the generic pretrained YOLO weights. Model weights are supplied separately. Use --weights to point at an existing local checkpoint.

## Dataset

[PKU-GoodsAD official download and dataset information](https://github.com/jianzhang96/GoodsAD#download)
