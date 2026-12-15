import numpy as np
import matplotlib.pyplot as plt
import torch
from torchvision.transforms.functional import to_pil_image


def visualize_explanation(image, result, class_name, save_path):
    """
    Displays and saves the original image, attribution heatmap,
    and heatmap overlay.
    """

    # Convert model input tensor into a displayable image
    input_tensor = result["input_tensor"].squeeze(0)

    # Convert normalized tensor back to a PIL image
    display_image = to_pil_image(input_tensor)

    # Convert heatmap to NumPy
    heatmap = result["heatmap"].numpy()

    # Create three-panel visualization
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Original model input image
    axes[0].imshow(display_image)
    axes[0].set_title("Model Input Image")
    axes[0].axis("off")

    # Attribution heatmap
    axes[1].imshow(heatmap, cmap="jet")
    axes[1].set_title("Patch Attribution Heatmap")
    axes[1].axis("off")

    # Overlay heatmap on model input image
    axes[2].imshow(display_image)
    axes[2].imshow(
        heatmap,
        cmap="jet",
        alpha=0.45,
        vmin=0,
        vmax=1
    )
    axes[2].set_title("Explanation Overlay")
    axes[2].axis("off")

    confidence = result["confidence"] * 100

    fig.suptitle(
        f"Prediction: {class_name} ({confidence:.2f}%)",
        fontsize=14
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()
    plt.close(fig)
