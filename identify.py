"""Identify one product in an image using a locally supplied YOLO checkpoint."""
import argparse
from pathlib import Path

from segmentation import describe, load_model, predict_one


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("weights/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("results/identification.jpg"))
    args = parser.parse_args()
    for path in (args.image, args.weights):
        if not path.is_file():
            parser.error(f"File not found: {path}")
    model = load_model(args.weights)
    result = predict_one(model, str(args.image))
    if not len(result.boxes):
        print("No confident product candidate. Try a closer, unobstructed photo.")
        return
    category, score = describe(result)
    print(f'Suggested dataset category: {category} ({score:.1%} detector score)')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.save(filename=str(args.output))
    print(f"Annotated photo: {args.output}")


if __name__ == "__main__":
    main()

