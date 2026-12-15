"""Index a local GoodsAD extraction and generate the severity review pilot."""
import csv
import random
from pathlib import Path

from app.build_dataset_v2_pilot import main as build_pilot
from app.config import CLASS_NAMES

ROOT = Path(__file__).resolve().parents[1]


def write(relative_path, rows):
    path = ROOT / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def scan(category, split):
    base = ROOT / "dataset" / category
    if not (base / split).is_dir():
        raise SystemExit(f"Missing {base / split}. See the README for the dataset layout.")
    for image in sorted((base / split).glob("*/*")):
        if image.suffix.lower() not in {".jpg", ".jpeg", ".png", ".mpo"}:
            continue
        label = image.parent.name
        mask = base / "ground_truth" / label / f"{image.stem}.png"
        if label != "good" and not mask.is_file():
            alternate = mask.with_name(f"{image.stem}_mask.png")
            if not alternate.is_file():
                raise SystemExit(f"Missing mask for {image.relative_to(ROOT)}")
            mask = alternate
        yield dict(
            image_id=f"{category}__{split}__{label}__{image.stem}",
            image_path=image.relative_to(ROOT).as_posix(), category=category,
            defect_status="NORMAL" if label == "good" else "DEFECTIVE",
            defect_type="" if label == "good" else label, original_split=split,
            product_id=image.stem.split("_")[0],
            mask_path="" if label == "good" else mask.relative_to(ROOT).as_posix(),
            source_dataset="PKU-GoodsAD",
        )


def main():
    if (ROOT / "artifacts/dataset_v2/manifest.csv").exists():
        raise SystemExit("Pilot already exists. Existing reviews were kept.")
    dev, holdout, train = [], [], []
    for index, category in enumerate(CLASS_NAMES):
        rows = list(scan(category, "test"))
        groups = sorted({row["product_id"] for row in rows})
        random.Random(42 + index).shuffle(groups)
        dev_groups = set(groups[:max(1, round(len(groups) * .25))])
        for row in rows:
            (dev if row["product_id"] in dev_groups else holdout).append(row)
        train.extend(row for row in scan(category, "train") if row["defect_status"] == "NORMAL")
    write("artifacts/patchcore/manifests/patchcore_development_manifest.csv", dev)
    write("artifacts/patchcore/manifests/patchcore_final_test_manifest.csv", holdout)
    write("artifacts/dataset_preparation/manifests/patchcore_train_manifest.csv", train)
    build_pilot()


if __name__ == "__main__":
    main()
