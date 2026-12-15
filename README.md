# Dataset V2 defect severity review

Review the original product photo, mask overlay, defect crop and existing label. Record a severity decision and justification, track review progress and export a CSV. Masks are existing annotations. This app reviews labels rather than detecting defects on new uploads.

## Setup

Download [PKU-GoodsAD](https://github.com/jianzhang96/GoodsAD#download) and extract the category folders into this layout:

    dataset/
      drink_bottle/
        train/good/
        test/good/
        test/cap_open/
        ground_truth/cap_open/
      cigarette_box/
      drink_can/
      food_bottle/
      food_box/
      food_package/
    app/
    configs/dataset_v2/severity_criteria.json

From the repository root in PowerShell:

    py -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m app.prepare_review_data
    .\.venv\Scripts\python.exe -m streamlit run app/dataset_review.py --server.address 127.0.0.1 --server.port 8547

Open http://127.0.0.1:8547. The initial pilot has 144 rows across six source categories. Generated manifests and review history live in artifacts/dataset_v2. Keep those files to resume reviewing. Re-running setup preserves existing review work.

## Optional AI suggestions

The dashboard works for manual review without an AI model. For advisory TinyCLIP suggestions:

    .\.venv\Scripts\python.exe -m pip install -r requirements-ai.txt
    .\.venv\Scripts\python.exe -m app.dataset_v2_audit --device cpu --allow-download

This downloads the public TinyCLIP checkpoint to your local model cache. The relative similarity score is not a calibrated probability. Bulk acceptance records that AI suggestions were accepted in bulk. Use individual reviews to record independent judgments.

Dataset photos, masks, model files and generated reviews are excluded from Git.
