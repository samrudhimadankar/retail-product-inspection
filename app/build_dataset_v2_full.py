"""Prepare the complete separate Dataset V2 manifest after pilot approval."""
import csv
import hashlib
import json
from pathlib import Path

from app.config import CLASS_NAMES, default_project_root
from app.dataset_v2_store import read_rows as read_manifest

ROOT=default_project_root()
OUT=ROOT/"artifacts/dataset_v2/full_manifest.csv"
SUMMARY=ROOT/"artifacts/dataset_v2/pilot_summary.json"
CRITERIA=ROOT/"configs/dataset_v2/severity_criteria.json"


def main():
    approval=json.loads(SUMMARY.read_text(encoding="utf-8"))
    if approval.get("pilot_status")!="approved":
        raise SystemExit("Human approval of the severity criteria and all pilot labels is required first.")
    sources=[
        (ROOT/"artifacts/dataset_preparation/manifests/patchcore_train_manifest.csv","train"),
        (ROOT/"artifacts/patchcore/manifests/patchcore_development_manifest.csv","development"),
        (ROOT/"artifacts/patchcore/manifests/patchcore_final_test_manifest.csv","holdout"),
    ]
    criteria=json.loads(CRITERIA.read_text(encoding="utf-8"))
    criteria_hash=hashlib.sha256(json.dumps(criteria,sort_keys=True,separators=(",",":")).encode("utf-8")).hexdigest()
    if approval.get("criteria_hash")!=criteria_hash:
        raise SystemExit("Severity criteria changed after approval. Re-review and approve the pilot again.")
    from app.validate_dataset_v2_pilot import validate
    problems=validate(require_review=True)
    if problems:
        raise SystemExit("Pilot approval failed validation: "+", ".join(problems))
    if OUT.exists():
        raise FileExistsError(f"Preserving existing Dataset V2 review data at {OUT}. Refusing to overwrite it.")
    result=[]
    for path,partition in sources:
        for source in read_manifest(path):
            if source["category"] not in CLASS_NAMES:
                raise ValueError(f"Unexpected category in {path}: {source['category']}")
            if not (ROOT/source["image_path"]).is_file():
                raise FileNotFoundError(ROOT/source["image_path"])
            mask=source.get("mask_path","")
            if source["defect_status"]=="DEFECTIVE" and (not mask or not (ROOT/mask).is_file()):
                raise FileNotFoundError(f"Missing ground-truth mask for {source['image_id']}")
            result.append({
                **source,
                "curation_split":partition,
                "severity_criteria_version":criteria["schema_version"],
                "geometry_json":"",
                "suggested_severity":"",
                "suggested_defect_type":"",
                "suggestion_source":"",
                "suggestion_confidence":"",
                "ai_explanation":"",
                "reviewed_severity":"",
                "reviewed_defect_type":"",
                "review_status":"pending",
                "reviewer":"",
                "labeling_justification":"",
                "updated_at":""
            })
    if len({r["image_id"] for r in result})!=len(result):
        raise ValueError("Source manifests overlap by image ID")
    fields=list(result[0])
    temporary=OUT.with_suffix(".partial")
    with temporary.open("w",newline="",encoding="utf-8-sig") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(result)
    temporary.replace(OUT)
    print(json.dumps({"rows":len(result),"categories":sorted({r["category"] for r in result}),
                      "partitions":{split:sum(r["curation_split"]==split for r in result)
                                    for split in ("train","development","holdout")},
                      "output":str(OUT)},indent=2))


if __name__=="__main__":main()
