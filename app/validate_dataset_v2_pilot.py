"""Check Dataset V2 pilot completeness before an explicit human approval."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from app.config import CLASS_NAMES, default_project_root

ROOT=default_project_root()
MANIFEST=ROOT/"artifacts/dataset_v2/manifest.csv"
SUMMARY=ROOT/"artifacts/dataset_v2/pilot_summary.json"
CRITERIA=json.loads((ROOT/"configs/dataset_v2/severity_criteria.json").read_text(encoding="utf-8"))
CRITICAL=("leak","puncture","seal","tamper","seam","bulg","opened","broken")


def validate(require_review=False):
    with MANIFEST.open(encoding="utf-8-sig",newline="") as stream:
        rows=list(csv.DictReader(stream))
    problems=[]
    if len(rows)!=144:
        problems.append(f"Expected 144 pilot rows, got {len(rows)}")
    if len({row["image_id"] for row in rows})!=len(rows):
        problems.append("Duplicate image IDs")
    counts=Counter()
    groups=defaultdict(set)
    seen_groups=defaultdict(set)
    for row in rows:
        counts[row["category"]]+=1
        if row["category"] not in CLASS_NAMES or row["curation_split"] not in {"development","holdout"}:
            problems.append(f"Invalid category or partition for {row['image_id']}")
        group=(row["category"],row["product_id"])
        if row["product_id"] in seen_groups[(row["category"],row["curation_split"])]:
            problems.append(f"Repeated product group within partition: {group}")
        seen_groups[(row["category"],row["curation_split"])].add(row["product_id"])
        groups[row["category"]].add((row["curation_split"],row["product_id"]))
        if not (ROOT/row["image_path"]).is_file():
            problems.append(f"Missing source image {row['image_path']}")
        mask=row["original_mask_path"]
        if row["original_defect_status"]=="DEFECTIVE" and (not mask or not (ROOT/mask).is_file()):
            problems.append(f"Defect mask missing for {row['image_id']}")
        if row["review_status"]!="pending":
            severity=row["reviewed_severity"]
            if severity not in {"0","1","2","3"}:
                problems.append(f"Reviewed row has no valid severity: {row['image_id']}")
            if not row["labeling_justification"].strip():
                problems.append(f"Reviewed row has no justification: {row['image_id']}")
            if severity=="0" and row["reviewed_defect_type"]:
                problems.append(f"Level 0 should not have a defect type: {row['image_id']}")
            risk=row["reviewed_defect_type"].lower()
            if severity in {"0","1"} and any(word in risk for word in CRITICAL):
                problems.append(f"Critical defect cannot be Level {severity}: {row['image_id']}")
        elif require_review:
            problems.append(f"Still pending: {row['image_id']}")
    for category in CLASS_NAMES:
        if counts[category]!=24:
            problems.append(f"{category} has {counts[category]} rows")
        development={sku for split,sku in groups[category] if split=="development"}
        holdout={sku for split,sku in groups[category] if split=="holdout"}
        if development & holdout:
            problems.append(f"{category} product groups cross development/holdout")
    summary=json.loads(SUMMARY.read_text(encoding="utf-8"))
    if require_review and summary["pilot_status"]!="approved":
        problems.append("Pilot has not received human approval")
    return problems


if __name__=="__main__":
    issues=validate(require_review=False)
    print(json.dumps({"rows":144,"issues":issues,"pilot_approved":json.loads(SUMMARY.read_text())["pilot_status"]=="approved"},indent=2))
    raise SystemExit(bool(issues))
