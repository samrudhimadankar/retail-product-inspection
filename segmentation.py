"""Shared single-product identification and segmentation."""
import os

os.environ.setdefault("YOLO_AUTOINSTALL", "false")
from ultralytics import YOLO

CATEGORIES = (
    "cigarette_box", "drink_bottle", "drink_can",
    "food_bottle", "food_box", "food_package",
)


def load_model(weights):
    return YOLO(str(weights), task="segment")


def predict_one(model, image, confidence=0.25):
    return model.predict(
        image, device="cpu", conf=confidence, max_det=1, verbose=False
    )[0]


def describe(result):
    index = int(result.boxes.cls[0])
    label = CATEGORIES[index] if 0 <= index < len(CATEGORIES) else result.names[index]
    return label, float(result.boxes.conf[0])
