"""Run with: python -m streamlit run dashboard.py"""
from io import BytesIO
import os
from pathlib import Path

from PIL import Image, ImageOps
import streamlit as st

from segmentation import describe, load_model, predict_one

st.set_page_config(page_title="Single product identification", layout="wide")
st.title("Single product identification")
st.caption("Upload a photo containing one retail product.")
weights = Path(os.environ.get("RETAIL_MODEL_WEIGHTS", "weights/best.pt"))
if not weights.is_file():
    st.info("Place your trained retail checkpoint at weights/best.pt or set RETAIL_MODEL_WEIGHTS.")
    st.stop()


@st.cache_resource
def model_for(path, modified):
    return load_model(path)


photo = st.file_uploader("Product photo", type=["jpg", "jpeg", "png"])
if photo and st.button("Identify product", type="primary"):
    try:
        with Image.open(BytesIO(photo.getvalue())) as source:
            if source.width * source.height > 25_000_000:
                raise ValueError("Please use a photo under 25 megapixels.")
            image = ImageOps.exif_transpose(source).convert("RGB")
        model = model_for(str(weights.resolve()), weights.stat().st_mtime_ns)
        result = predict_one(model, image)
        if not len(result.boxes):
            st.warning("No confident product candidate. Try a closer photo.")
        else:
            label, score = describe(result)
            st.subheader(label.replace("_", " ").capitalize())
            st.write(f"Detector score: {score:.1%}")
            left, right = st.columns(2)
            left.image(image, caption="Original")
            right.image(result.plot()[..., ::-1], caption="Product segmentation")
    except (OSError, ValueError, RuntimeError) as exc:
        st.error(f"Identification could not complete: {exc}")
