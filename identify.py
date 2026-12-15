"""Identify one product in an image using a locally supplied YOLO checkpoint."""
import argparse
from pathlib import Path

from ultralytics import YOLO

CATEGORIES = ("cigarette_box", "drink_bottle", "drink_can", "food_bottle", "food_box", "food_package")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("weights/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("results/identification.jpg"))
    args = parser.parse_args()
    for path in (args.image, args.weights):
        if not path.is_file():
            parser.error(f"File not found: {path}")
    model = YOLO(str(args.weights), task="segment")
    result = model.predict(str(args.image), device="cpu", conf=0.25, max_det=1, verbose=False)[0]
    if not len(result.boxes):
        print("No confident product candidate. Try a closer, unobstructed photo.")
        return
    index = int(result.boxes.cls[0])
    category = CATEGORIES[index] if 0 <= index < len(CATEGORIES) else model.names[index]
    print(f"Suggested dataset category: {category} ({float(result.boxes.conf[0]):.1%} detector score)")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.save(filename=str(args.output))
    print(f"Annotated photo: {args.output}")


if __name__ == "__main__":
    main()
