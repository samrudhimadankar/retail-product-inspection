"""Create a group-aware Dataset V2 review pilot without modifying source data."""
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from app.config import CLASS_NAMES, default_project_root
from app.dataset_v2_store import read_rows as read_manifest

ROOT = default_project_root()
BASE = ROOT / "artifacts/patchcore/manifests"
OUT = ROOT / "artifacts/dataset_v2"
LIMIT_PER_CATEGORY = 24
PER_PARTITION = 12
SEED = 20261212


def rows_for(path, split):
    rows = read_manifest(path)
    for row in rows:
        row["curation_split"] = split
    return rows


def choose_partition(rows, target, rng):
    by_group = defaultdict(list)
    for row in rows:
        group = row.get("product_id", "").strip() or row["image_id"]
        by_group[group].append(row)

    defective = defaultdict(list)
    normal = []
    for group, samples in by_group.items():
        rng.shuffle(samples)
        row = samples[0]
        if row["defect_status"] == "DEFECTIVE":
            defective[row.get("defect_type") or "untyped"].append((group, row))
        else:
            normal.append((group, row))

    chosen = []
    used = set()
    defect_types = sorted(defective)
    for defect_type in defect_types:
        options = defective[defect_type]
        rng.shuffle(options)
        if options and len(chosen) < target:
            chosen.append(options[0])
            used.add(options[0][0])

    remaining_defects = []
    for defect_type, options in defective.items():
        remaining_defects.extend(item for item in options if item[0] not in used)
    rng.shuffle(remaining_defects)
    rng.shuffle(normal)

    desired_defects = min(target, max(len(chosen), target // 2))
    for item in remaining_defects:
        if len(chosen) >= desired_defects:
            break
        chosen.append(item)
        used.add(item[0])
    selected_normals = normal[: max(0, target - len(chosen))]
    chosen.extend(selected_normals)
    used.update(group for group, _ in selected_normals)
    if len(chosen) < target:
        remaining = [item for item in remaining_defects if item[0] not in used]
        chosen.extend(remaining[: target - len(chosen)])
    if len(chosen) != target:
        raise ValueError(f"Found only {len(chosen)} independent groups, need {target}")
    return [item[1] for item in chosen]


def main():
    development = rows_for(BASE / "patchcore_development_manifest.csv", "development")
    holdout = rows_for(BASE / "patchcore_final_test_manifest.csv", "holdout")
    criteria = json.loads((ROOT / "configs/dataset_v2/severity_criteria.json").read_text(encoding="utf-8"))
    output = []
    for category in CLASS_NAMES:
        rng = random.Random(SEED + CLASS_NAMES.index(category))
        category_rows = [row for row in development + holdout if row["category"] == category]
        dev = choose_partition([r for r in category_rows if r["curation_split"] == "development"], PER_PARTITION, rng)
        test = choose_partition([r for r in category_rows if r["curation_split"] == "holdout"], PER_PARTITION, rng)
        for row in dev + test:
            mask = row.get("mask_path", "")
            image = (ROOT / row["image_path"]).resolve()
            mask_path = (ROOT / mask).resolve() if mask else None
            if not image.is_file():
                raise FileNotFoundError(image)
            if row["defect_status"] == "DEFECTIVE" and (not mask_path or not mask_path.is_file()):
                raise FileNotFoundError(f"Missing original defect mask for {row['image_id']}")
            output.append({
                "image_id": row["image_id"], "image_path": row["image_path"], "category": category,
                "curation_split": row["curation_split"], "original_split": row.get("original_split", "test"),
                "product_id": row.get("product_id", ""), "duplicate_group_id": row.get("duplicate_group_id", ""),
                "source_dataset": row.get("source_dataset", ""), "image_width": row.get("image_width", ""),
                "image_height": row.get("image_height", ""),
                "original_defect_status": row["defect_status"], "original_defect_type": row.get("defect_type", ""),
                "original_mask_path": mask, "severity_criteria_version": criteria["schema_version"],
                "geometry_json": "", "suggested_severity": "", "suggested_defect_type": "",
                "suggestion_source": "", "suggestion_confidence": "", "ai_explanation": "",
                "reviewed_severity": "", "reviewed_defect_type": "", "review_status": "pending",
                "reviewer": "", "labeling_justification": "", "updated_at": ""
            })
    columns = list(output[0])
    if len({row["image_id"] for row in output}) != len(output):
        raise ValueError("Pilot selection repeated a source image")
    OUT.mkdir(parents=True, exist_ok=True)
    destination = OUT / "manifest.csv"
    if destination.exists():
        raise FileExistsError(f"Preserving existing review data at {destination}. Refusing to regenerate the pilot manifest.")
    temporary = destination.with_suffix(".partial")
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(output)
    temporary.replace(destination)
    counts = Counter((r["category"], r["curation_split"], r["original_defect_status"]) for r in output)
    summary = {
        "pilot_status": "awaiting_human_approval",
        "rows": len(output),
        "per_category": {category: sum(r["category"] == category for r in output) for category in CLASS_NAMES},
        "original_label_counts": {label: sum(r["original_defect_status"] == label for r in output)
                                  for label in ("NORMAL", "DEFECTIVE")},
        "mask_count": sum(bool(r["original_mask_path"]) for r in output),
        "defect_type_counts": dict(sorted(Counter(r["original_defect_type"] for r in output
                                                   if r["original_defect_type"]).items())),
        "partition_counts": {f"{category}/{split}/{label}": count for (category, split, label), count in sorted(counts.items())},
        "selection_seed": SEED,
        "selection_method": "24 images per category, 12 from development and 12 from final holdout, one image per product group within each partition. Defect types and normal labels were sampled deterministically.",
        "not_for_training": "Development and holdout pilot labels must remain outside any fit or threshold selection. The reviewed holdout may only support a separately reported audit after labels are frozen."
    }
    (OUT / "pilot_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
