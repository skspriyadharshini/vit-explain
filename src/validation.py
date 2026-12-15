
import torch


def validate_explanation(explainer, image_tensor, heatmap, class_index):
    """
    Compares the predicted class score after masking:
    1. The most relevant image patches.
    2. Random image patches.

    A larger score drop for important patches provides
    evidence that the attribution map is meaningful.
    """

    model = explainer.model
    device = explainer.device

    image_tensor = image_tensor.to(device)

    # Original prediction score
    with torch.no_grad():
        original_score = model(image_tensor)[0, class_index].item()

    # Convert heatmap into 14x14 patch relevance scores
    patch_scores = torch.nn.functional.adaptive_avg_pool2d(
        heatmap.unsqueeze(0).unsqueeze(0),
        (14, 14)
    ).flatten()

    number_of_patches = patch_scores.numel()

    # Select the top 20% most relevant patches
    number_to_mask = max(1, int(number_of_patches * 0.20))

    important_indices = torch.topk(
        patch_scores, number_to_mask
    ).indices

    # Select an equal number of random patches
    random_indices = torch.randperm(number_of_patches)[:number_to_mask]

    # Convert patch indices into image coordinates
    def mask_patches(indices):
        masked_image = image_tensor.clone()

        for index in indices.tolist():
            row = index // 14
            col = index % 14

            y1, y2 = row * 16, (row + 1) * 16
            x1, x2 = col * 16, (col + 1) * 16

            # Replace patch with zero-valued pixels
            masked_image[:, :, y1:y2, x1:x2] = 0

        return masked_image

    important_masked = mask_patches(important_indices)
    random_masked = mask_patches(random_indices)

    # Evaluate masked images
    with torch.no_grad():
        important_score = model(important_masked)[0, class_index].item()
        random_score = model(random_masked)[0, class_index].item()

    important_drop = original_score - important_score
    random_drop = original_score - random_score

    return {
        "original_score": original_score,
        "important_masked_score": important_score,
        "random_masked_score": random_score,
        "important_score_drop": important_drop,
        "random_score_drop": random_drop
    }
