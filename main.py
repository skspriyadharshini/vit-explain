
import argparse
from pathlib import Path

import torch
from PIL import Image

from src.explainer import ViTExplainer
from src.visualization import visualize_explanation
from src.validation import validate_explanation


def main():
    parser = argparse.ArgumentParser(
        description="Vision Transformer Image Explainability"
    )

    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to the input image"
    )

    args = parser.parse_args()

    image_path = Path(args.image)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Load input image
    image = Image.open(image_path).convert("RGB")

    # Initialize pretrained ViT
    print("Loading pretrained Vision Transformer...")
    explainer = ViTExplainer()

    print(f"Using device: {explainer.device}")

    # Generate explanation
    print("Generating prediction and attribution map...")
    result = explainer.explain(image)

    # Get ImageNet class name
    categories = explainer.weights.meta["categories"]
    class_name = categories[result["class_index"]]

    print("\nPrediction Results")
    print("------------------")
    print(f"Predicted class: {class_name}")
    print(f"Confidence: {result['confidence'] * 100:.2f}%")

    # Save visualization
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    output_path = output_dir / f"{image_path.stem}_explanation.png"

    visualize_explanation(
        image,
        result,
        class_name,
        output_path
    )

    print(f"\nVisualization saved to: {output_path}")

    # Validate attribution
    print("\nRunning patch occlusion validation...")

    validation = validate_explanation(
        explainer,
        result["input_tensor"],
        result["heatmap"],
        result["class_index"]
    )

    print("\nValidation Results")
    print("------------------")

    for key, value in validation.items():
        print(f"{key}: {value:.4f}")

    print("\nProject completed successfully!")


if __name__ == "__main__":
    main()
