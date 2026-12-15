"""Suggest Dataset V2 labels with local OpenAI CLIP zero-shot image/text similarity."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from app.config import default_project_root
from app.dataset_v2_store import merge_ai_suggestions

ROOT = default_project_root()
MANIFEST = ROOT / "artifacts/dataset_v2/manifest.csv"
CRITERIA = json.loads((ROOT / "configs/dataset_v2/severity_criteria.json").read_text(encoding="utf-8"))
CRITICAL_WORDS = ("leak", "puncture", "seal", "tamper", "seam", "bulg", "cap_open", "opened", "broken")
AI_FIELDS = ("geometry_json", "suggested_severity", "suggested_defect_type", "suggestion_source",
             "suggestion_confidence", "ai_explanation")
DEFECT_TERMS = {
    "surface_damage": "scratches, scuffs, dents, coating damage or other surface marks",
    "surface_anomaly": "scratches, tears, punctures, creases, print or surface anomalies",
    "deformation": "dents, crushed panels, distorted bodies, bulging or collapsed shape",
    "opened": "open flaps, opened packages, broken tamper features or compromised seams",
    "cap_open": "an open or missing cap, broken tamper ring or opened closure",
    "cap_half_open": "a partly unscrewed, cross-threaded or incompletely seated cap",
    "broken": "tears, punctures, split seams, broken closures or exposed contents",
    "leakage": "visible leaking liquid or a leaking closure or seam",
    "straw_missing": "a missing or detached expected straw",
}


def geometry(image, mask):
    height, width = image.shape[:2]
    result = {"image_width": width, "image_height": height}
    if mask is None or not np.any(mask):
        result.update(mask_available=False, defect_area_fraction=None, bbox_xyxy=None, components=0)
        return result
    binary = np.where(mask > 0, 255, 0).astype(np.uint8)
    ys, xs = np.where(binary > 0)
    x1,x2 = int(xs.min()), int(xs.max()) + 1
    y1,y2 = int(ys.min()), int(ys.max()) + 1
    count, _ = cv2.connectedComponents(binary)
    result.update(mask_available=True, defect_area_fraction=float((binary>0).mean()),
                  bbox_xyxy=[x1,y1,x2,y2], bbox_area_fraction=float((x2-x1)*(y2-y1)/(width*height)),
                  components=count-1)
    return result


def crop_for_vlm(image, mask):
    h,w=image.shape[:2]
    if mask is None or not np.any(mask):
        return image
    ys,xs=np.where(mask>0)
    x1,x2=xs.min(),xs.max()+1
    y1,y2=ys.min(),ys.max()+1
    padx=max(12,int((x2-x1)*.25))
    pady=max(12,int((y2-y1)*.25))
    return image[max(0,y1-pady):min(h,y2+pady), max(0,x1-padx):min(w,x2+padx)]


def make_prompts(category, defect_type):
    rule = CRITERIA["categories"][category]["defect_rules"].get(
        defect_type, "Judge visible package integrity and functional impact.")
    rule = " ".join(rule.split()[:18])
    terms = DEFECT_TERMS.get(defect_type, defect_type.replace("_", " "))
    severity = [
        f"A clear inspection photo of a normal, commercially acceptable {category}, intact and functional.",
        f"A clear inspection photo of a {category} with only a minor cosmetic {terms} imperfection. It remains sealed, intact, functional and commercially acceptable. Category acceptance rule: {rule}",
        f"A clear inspection photo of a {category} with moderate or ambiguous {terms} damage. A human should review its integrity or commercial acceptability. Category acceptance rule: {rule}",
        f"A clear inspection photo of a {category} with major {terms} damage that compromises structure, seal, containment or normal function and is unacceptable. Category acceptance rule: {rule}"
    ]
    types = sorted(CRITERIA["categories"][category]["defect_rules"])
    if defect_type and defect_type not in types:
        types.append(defect_type)
    descriptions = [f"A product inspection photo showing {DEFECT_TERMS.get(name,name.replace('_',' '))} on a {category}."
                    for name in types]
    return severity, types, descriptions


def build_explanation(row, severity, defect_type, confidence, measures):
    existing_type = row["original_defect_type"] or ""
    critical_basis = sorted({word for word in CRITICAL_WORDS
                             if word in (existing_type + " " + defect_type).lower()})
    explanation = (
        f"Advisory severity suggestion: Level {severity}. Its closest defect-type description was "
        f"'{defect_type.replace('_', ' ')}'. Existing label: {row['original_defect_status']} / "
        f"{existing_type or 'no subtype'}. Mask geometry: "
        f"{measures.get('defect_area_fraction', 'not available')} area fraction, "
        f"{measures.get('components', 'not available')} components. "
    )
    if critical_basis:
        explanation += (
            "A critical-rule guardrail applies a minimum of Level 2 because the existing or suggested type "
            f"contains ({', '.join(critical_basis)}). The raw TinyCLIP top severity class was not stored "
            f"separately; its maximum similarity score ({confidence:.3f}) is not confidence in the final level. "
        )
    else:
        explanation += (
            f"TinyCLIP ranked this severity description highest (relative similarity score {confidence:.3f}). "
        )
    return explanation + (
        "TinyCLIP scores are relative suggestions, not calibrated probabilities or severity measurements. "
        "Confirm the visible evidence against the written criteria."
    )


def classify(image_bgr, processor, model, device, category, original_type):
    full = cv2.cvtColor(image_bgr,cv2.COLOR_BGR2RGB)
    image = processor(images=full,return_tensors="pt").pixel_values.to(device)
    severity_prompts,types,type_prompts=make_prompts(category,original_type)
    inputs=processor(text=severity_prompts+type_prompts,images=full,return_tensors="pt",padding=True).to(device)
    with torch.inference_mode():
        output=model(**inputs)
        logits=output.logits_per_image[0].float()
        probabilities=logits.softmax(0)
    severity_values=probabilities[:4].cpu().numpy()
    type_values=probabilities[4:].cpu().numpy()
    severity=int(severity_values.argmax())
    defect_type=types[int(type_values.argmax())]
    return severity, defect_type, float(severity_values.max()), severity_values.tolist(), full


def run(model_id, allow_download, device, manifest=MANIFEST):
    try:
        from transformers import CLIPModel, CLIPProcessor
    except ImportError as exc:
        raise RuntimeError("Install optional VLM dependencies with: pip install -r requirements_dataset_audit.txt") from exc
    processor=CLIPProcessor.from_pretrained(model_id,local_files_only=not allow_download)
    model=CLIPModel.from_pretrained(model_id,local_files_only=not allow_download).to(device).eval()
    with manifest.open(encoding="utf-8-sig",newline="") as stream:
        rows=list(csv.DictReader(stream))
    fields=list(rows[0])
    for index,row in enumerate(rows,1):
        if row["review_status"] != "pending":
            continue
        if row["suggested_severity"]:
            # Refresh explanation text without rerunning or changing model suggestions.
            try:
                measures=json.loads(row["geometry_json"] or "{}")
                row["ai_explanation"]=build_explanation(
                    row, int(row["suggested_severity"]), row["suggested_defect_type"],
                    float(row["suggestion_confidence"] or 0), measures)
            except (TypeError, ValueError, json.JSONDecodeError):
                pass
            continue
        image_path=(ROOT/row["image_path"]).resolve()
        image=cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)
        mask_path=(ROOT/row["original_mask_path"]).resolve() if row["original_mask_path"] else None
        mask=cv2.imread(str(mask_path),cv2.IMREAD_GRAYSCALE) if mask_path else None
        if mask is not None and mask.shape[:2] != image.shape[:2]:
            mask=cv2.resize(mask,(image.shape[1],image.shape[0]),interpolation=cv2.INTER_NEAREST)
        measures=geometry(image,mask)
        row["geometry_json"]=json.dumps(measures,separators=(",",":"))
        roi=crop_for_vlm(image,mask)
        category=row["category"]
        existing=row["original_defect_type"] or "visible condition"
        sev_prompts,types,type_prompts=make_prompts(category,existing)
        pil=__import__("PIL.Image",fromlist=["Image"])
        pil_images=[pil.fromarray(cv2.cvtColor(view,cv2.COLOR_BGR2RGB)) for view in (image,roi)]
        inputs=processor(text=sev_prompts+type_prompts,images=pil_images,return_tensors="pt",
                         padding=True,truncation=True,max_length=77).to(device)
        with torch.inference_mode():
            logits=model(**inputs).logits_per_image.float().mean(0)
        sev_probs=logits[:4].softmax(0).cpu().numpy()
        type_probs=logits[4:].softmax(0).cpu().numpy()
        severity=int(sev_probs.argmax())
        defect_type=types[int(type_probs.argmax())]
        critical_basis=sorted({word for word in CRITICAL_WORDS
                               if word in (existing+" "+defect_type).lower()})
        critical=bool(critical_basis)
        if critical and severity < 2:
            severity=2
        original=row["original_defect_status"]
        row["suggested_severity"]=str(severity)
        row["suggested_defect_type"]="" if severity==0 else defect_type
        row["suggestion_source"]=model_id
        row["suggestion_confidence"]=f"{float(sev_probs.max()):.6f}"
        row["ai_explanation"]=build_explanation(
            row, severity, defect_type, float(sev_probs.max()), measures)
        print(f"{index}/{len(rows)} {category} {row['image_id']} -> L{severity}",flush=True)
        if index % 8 == 0:
            save_manifest(rows, manifest)
    save_manifest(rows, manifest)


def save_manifest(rows, manifest):
    merge_ai_suggestions(manifest, rows, AI_FIELDS)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",default="wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M")
    parser.add_argument("--allow-download",action="store_true",help="Download model weights from Hugging Face if absent from cache.")
    parser.add_argument("--download-only",action="store_true",help="Cache the pretrained model without running image inference.")
    parser.add_argument("--manifest",type=Path,default=MANIFEST,help="Separate Dataset V2 audit manifest.")
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    args=parser.parse_args()
    if args.download_only:
        if not args.allow_download:
            parser.error("--download-only also requires --allow-download")
        from huggingface_hub import snapshot_download
        snapshot_download(args.model,allow_patterns=["*.json","*.safetensors","merges.txt","vocab.json","*.txt"])
        print(f"Cached {args.model}",flush=True)
        raise SystemExit(0)
    manifest=args.manifest.resolve()
    if manifest!=MANIFEST.resolve():
        approval=json.loads((ROOT/"artifacts/dataset_v2/pilot_summary.json").read_text(encoding="utf-8"))
        if approval.get("pilot_status")!="approved":
            parser.error("Full-dataset AI review is locked until the pilot criteria and labels receive human approval.")
    if not manifest.is_file():
        parser.error(f"Dataset V2 manifest does not exist: {manifest}")
    torch.set_num_threads(2)
    run(args.model,args.allow_download,args.device,manifest)
