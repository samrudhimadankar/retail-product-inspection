"""Human review UI for the immutable-source Dataset V2 severity pilot."""
import hashlib
import sys
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.dataset_v2_store import read_rows, save_manual_review

ROOT = Path(__file__).resolve().parents[1]
PILOT_MANIFEST = ROOT / "artifacts/dataset_v2/manifest.csv"
FULL_MANIFEST = ROOT / "artifacts/dataset_v2/full_manifest.csv"
SUMMARY_PATH = ROOT / "artifacts/dataset_v2/pilot_summary.json"
UNDO = ROOT / "artifacts/dataset_v2/undo.json"
HISTORY = ROOT / "artifacts/dataset_v2/review_history.jsonl"
MANUAL_FIELDS = ("reviewed_severity", "reviewed_defect_type", "review_status",
                 "reviewer", "labeling_justification", "updated_at")
CRITERIA = json.loads((ROOT / "configs/dataset_v2/severity_criteria.json").read_text(encoding="utf-8"))
LEVELS = {0: "Level 0 · Normal", 1: "Level 1 · Minor acceptable cosmetic",
          2: "Level 2 · Moderate or ambiguous · Review", 3: "Level 3 · Major unacceptable"}

st.set_page_config(page_title="Dataset V2 curation", layout="wide")
st.title("Dataset V2 · Severity review")
st.caption("Source images, labels, masks and model artifacts remain read-only. Reviews are saved to a separate manifest.")
pilot_summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8")) if SUMMARY_PATH.exists() else {}
if pilot_summary.get("pilot_status") == "approved" and FULL_MANIFEST.exists():
    selection = st.sidebar.selectbox("Manifest", ["Pilot · 144 images", "Complete dataset"])
    MANIFEST = FULL_MANIFEST if selection == "Complete dataset" else PILOT_MANIFEST
else:
    MANIFEST = PILOT_MANIFEST
    if pilot_summary.get("pilot_status") == "approved":
        st.sidebar.caption("Pilot approved. Prepare the complete review manifest with app.build_dataset_v2_full.")
with st.expander("Generate advisory CLIP suggestions"):
    st.write("CLIP suggestions run on your computer and remain unapproved until a person reviews each sample. The TinyCLIP checkpoint is already cached locally.")
    command = "python -m app.dataset_v2_audit --device cpu"
    if MANIFEST == FULL_MANIFEST:
        command += " --manifest artifacts/dataset_v2/full_manifest.csv"
    st.code(command, language="powershell")
    st.caption("Scores are relative text-image similarities. Review damaged closures, seals, punctures, seams, leaks and bulging cans carefully.")
if not MANIFEST.is_file():
    st.error("Download the dataset and run python -m app.prepare_review_data from the repository root.")
    st.stop()


def load_rows():
    return read_rows(MANIFEST)


def save_rows(rows):
    save_manual_review(MANIFEST, rows, MANUAL_FIELDS)


def write_history(operation, before, after):
    event = {"timestamp": datetime.now(timezone.utc).isoformat(), "operation": operation,
             "before": before, "after": after}
    with HISTORY.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False) + "\n")
    UNDO.write_text(json.dumps({"before": before}, ensure_ascii=False), encoding="utf-8")


def revoke_pilot_approval():
    if MANIFEST != PILOT_MANIFEST:
        return
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    if summary.get("pilot_status") == "approved":
        summary["pilot_status"] = "awaiting_human_approval"
        summary.pop("criteria_approved_at", None)
        summary.pop("criteria_hash", None)
        temporary = SUMMARY_PATH.with_suffix(".partial")
        temporary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        temporary.replace(SUMMARY_PATH)


def load_cv_image(path):
    image = cv2.imread(str(path))
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image is not None else None


rows = load_rows()
frame = pd.DataFrame(rows)
for column in ("suggested_severity", "reviewed_severity"):
    frame[column] = frame[column].replace("", pd.NA)

cols = st.columns(4)
cols[0].metric("Pilot images", len(frame))
cols[1].metric("Reviewed", int((frame.review_status != "pending").sum()))
cols[2].metric("Awaiting review", int((frame.review_status == "pending").sum()))
cols[3].metric("Approval", f"{(frame.review_status == 'approved').mean():.0%}")
with st.expander("Acceptance criteria"):
    st.write(CRITERIA["severity"])
    for category_name, entry in CRITERIA["categories"].items():
        with st.expander(category_name.replace("_", " ").title()):
            st.write(entry["product_scope"])
            st.json(entry["defect_rules"])
    st.write("Critical defect rules")
    st.write(CRITERIA["global_escalation_rules"])

st.subheader("Filter the pilot")
filters = st.columns(6)
category = filters[0].selectbox("Category", ["All"] + sorted(frame.category.unique()))
partition = filters[1].selectbox("Partition", ["All", "development", "holdout"])
status = filters[2].selectbox("Review status", ["All", "pending", "approved", "corrected", "rejected"])
original = filters[3].selectbox("Original label", ["All"] + sorted(frame.original_defect_status.unique()))
subtype_options = ["All"] + sorted(value for value in frame.original_defect_type.unique() if value)
subtype = filters[4].selectbox("Defect type", subtype_options)
severity_filter = filters[5].selectbox("Suggested severity", ["All", "0", "1", "2", "3", "No suggestion"])
filtered = frame.copy()
if category != "All":
    filtered = filtered[filtered.category == category]
if partition != "All":
    filtered = filtered[filtered.curation_split == partition]
if status != "All":
    filtered = filtered[filtered.review_status == status]
if original != "All":
    filtered = filtered[filtered.original_defect_status == original]
if subtype != "All":
    filtered = filtered[filtered.original_defect_type == subtype]
if severity_filter == "No suggestion":
    filtered = filtered[filtered.suggested_severity.isna()]
elif severity_filter != "All":
    filtered = filtered[filtered.suggested_severity.astype("string") == severity_filter]
st.caption(f"Showing {len(filtered)} of {len(frame)} pilot images")
if filtered.empty:
    st.info("No images match these filters.")
    st.stop()

pending_ids = set(filtered.loc[filtered.review_status == "pending", "image_id"])
if st.button(f"Approve all {len(pending_ids)} visible suggestions", disabled=not pending_ids):
    after = []
    for row in rows:
        if row["image_id"] in pending_ids and row["suggested_severity"]:
            previous = dict(row)
            row["reviewed_severity"] = row["suggested_severity"]
            row["reviewed_defect_type"] = row["suggested_defect_type"]
            row["review_status"] = "approved"
            row["labeling_justification"] = row["ai_explanation"]
            row["reviewer"] = "bulk-approval"
            row["updated_at"] = datetime.now(timezone.utc).isoformat()
            after.append({"image_id": row["image_id"], "previous": previous, "updated": dict(row)})
    if after:
        write_history("bulk_approve", [change["previous"] for change in after], after)
        save_rows([change["updated"] for change in after])
        revoke_pilot_approval()
        st.rerun()
    else:
        st.warning("No visible rows have AI suggestions yet.")

left, right = st.columns([1.05, 1])
with left:
    image_id = st.selectbox("Image", filtered.image_id.tolist())
    record = next(row for row in rows if row["image_id"] == image_id)
    image_path = (ROOT / record["image_path"]).resolve()
    image = load_cv_image(image_path)
    st.image(image, caption=f"{record['category']} · {record['curation_split']} · SKU {record['product_id']}")
    mask_path = (ROOT / record["original_mask_path"]).resolve() if record["original_mask_path"] else None
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) if mask_path else None
    if mask is not None and image is not None:
        if mask.shape[:2] != image.shape[:2]:
            mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        overlay = image.copy()
        active = mask > 0
        tint = np.zeros_like(image)
        tint[:, :, 0] = 255
        overlay[active] = (0.45 * overlay[active] + 0.55 * tint[active]).astype(np.uint8)
        ys, xs = np.where(active)
        st.image(overlay, caption="Original defect mask overlay")
        if len(xs):
            pad_x = max(32, int((xs.max() - xs.min() + 1) * 0.5))
            pad_y = max(32, int((ys.max() - ys.min() + 1) * 0.5))
            x1 = max(0, int(xs.min()) - pad_x)
            x2 = min(image.shape[1], int(xs.max()) + 1 + pad_x)
            y1 = max(0, int(ys.min()) - pad_y)
            y2 = min(image.shape[0], int(ys.max()) + 1 + pad_y)
            st.image(image[y1:y2, x1:x2], caption="Zoomed defect region", width=400)
    st.markdown(f"**Existing label**  {record['original_defect_status']} · {record['original_defect_type'] or 'no defect subtype'}")
    st.markdown(f"**Source partition**  {record['original_split']} · curation view {record['curation_split']}")
    if record["geometry_json"]:
        st.json(json.loads(record["geometry_json"]))

with right:
    suggestion = LEVELS.get(int(record["suggested_severity"]), "Not generated") if record["suggested_severity"] else "Not generated"
    st.markdown(f"**AI suggestion**  {suggestion}")
    st.markdown(f"**Suggested defect type**  {record['suggested_defect_type'] or '—'}")
    critical_terms = ("leak", "puncture", "seal", "tamper", "seam", "bulg", "cap_open", "opened", "broken")
    has_critical_term = any(term in (record["original_defect_type"] + " " + record["suggested_defect_type"]).lower()
                            for term in critical_terms)
    score_note = ("maximum relative similarity (not calibrated)" if has_critical_term
                  else "relative similarity score, not calibrated")
    st.caption(f"Suggestion source: {record['suggestion_source'] or 'Not run'} · {score_note}: {record['suggestion_confidence'] or '—'}")
    st.write(record["ai_explanation"] or "Run the local CLIP auditing command to generate advisory suggestions. Until then, review against the written criteria.")
    st.divider()
    current_level = int(record["reviewed_severity"]) if record["reviewed_severity"] else int(record["suggested_severity"]) if record["suggested_severity"] else 2
    choices = list(LEVELS)
    selected_level = st.selectbox("Human-approved severity", choices, index=choices.index(current_level),
                                  format_func=lambda value: LEVELS[value])
    defect_type = st.text_input("Human-approved defect type",
                               value=record["reviewed_defect_type"] or record["suggested_defect_type"] or record["original_defect_type"])
    default_status = {"approved": 0, "corrected": 1, "rejected": 2}.get(record["review_status"], 0)
    decision = st.selectbox("Review status", ["approved", "corrected", "rejected"], index=default_status)
    justification = st.text_area("Labeling justification", value=record["labeling_justification"] or "", height=110)
    if st.button("Save human review", type="primary"):
        risk_type = defect_type.lower()
        critical = any(word in risk_type for word in ("leak", "puncture", "seal", "tamper", "seam", "bulg", "opened", "broken"))
        if critical and selected_level < 2:
            st.error("This defect type requires at least Level 2 review under the acceptance criteria.")
            st.stop()
        if not justification.strip():
            st.error("Add a short reason that supports the severity decision.")
            st.stop()
        previous = dict(record)
        record["reviewed_severity"] = str(selected_level)
        record["reviewed_defect_type"] = "" if selected_level == 0 else defect_type.strip()
        record["review_status"] = decision
        record["reviewer"] = "human"
        record["labeling_justification"] = justification.strip()
        record["updated_at"] = datetime.now(timezone.utc).isoformat()
        write_history("single_review", [previous], [{"image_id": image_id, "previous": previous, "updated": dict(record)}])
        save_rows([record])
        revoke_pilot_approval()
        st.rerun()

st.divider()
undo_col, export_col = st.columns([1, 3])
with undo_col:
    if UNDO.exists() and st.button("Undo last review change"):
        prior = json.loads(UNDO.read_text(encoding="utf-8"))["before"]
        by_id = {row["image_id"]: row for row in rows}
        for old in prior:
            by_id[old["image_id"]].update(old)
        save_rows(prior)
        revoke_pilot_approval()
        UNDO.unlink()
        st.rerun()
with export_col:
    with MANIFEST.open("r", encoding="utf-8-sig") as handle:
        filename = "dataset_v2_full_review_manifest.csv" if MANIFEST == FULL_MANIFEST else "dataset_v2_pilot_review_manifest.csv"
        st.download_button("Export Dataset V2 CSV", handle.read(), file_name=filename, mime="text/csv")
progress = frame.groupby("category").review_status.apply(lambda values: int((values != "pending").sum())).to_dict()
st.caption(f"Reviewed images by category: {progress}")
summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
if MANIFEST == PILOT_MANIFEST and summary["pilot_status"] != "approved":
    st.info("Final pilot approval requires an individual review for each image. Bulk acceptance alone does not qualify.")
    approve_criteria = st.checkbox("I approve the category severity criteria and all reviewed pilot labels.")
    complete = all(row["review_status"] in {"approved", "corrected", "rejected"} and
                   row["reviewed_severity"] in {"0", "1", "2", "3"} and row["reviewer"] == "human" for row in rows)
    if st.button("Approve criteria and pilot", disabled=not approve_criteria or not complete):
        summary["pilot_status"] = "approved"
        summary["criteria_approved_at"] = datetime.now(timezone.utc).isoformat()
        summary["criteria_hash"] = hashlib.sha256(
            json.dumps(CRITERIA, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        temporary = SUMMARY_PATH.with_suffix(".partial")
        temporary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        temporary.replace(SUMMARY_PATH)
        st.success("Pilot approval recorded.")
        st.rerun()
