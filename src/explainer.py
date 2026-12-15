
import torch
import torch.nn.functional as F
from torchvision.models import vit_b_16, ViT_B_16_Weights


class ViTExplainer:
    """
    Generates gradient-based patch attribution maps
    for a pretrained Vision Transformer.
    """

    def __init__(self, device=None):
        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Load pretrained Vision Transformer
        self.weights = ViT_B_16_Weights.DEFAULT
        self.model = vit_b_16(weights=self.weights)
        self.model.to(self.device)
        self.model.eval()

        self.activations = None
        self.gradients = None

        # Capture the final encoder block's normalized input
        target_layer = self.model.encoder.layers[-1].ln_1

        target_layer.register_forward_hook(self._save_activations)
        target_layer.register_full_backward_hook(self._save_gradients)

        self.transform = self.weights.transforms()

    def _save_activations(self, module, inputs, output):
        self.activations = output

    def _save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def explain(self, image):
        """
        Returns the predicted class, confidence and
        a 14x14 gradient-weighted patch attribution map.
        """

        input_tensor = self.transform(image).unsqueeze(0)
        input_tensor = input_tensor.to(self.device)

        self.model.zero_grad(set_to_none=True)

        with torch.enable_grad():
            scores = self.model(input_tensor)
            probabilities = torch.softmax(scores, dim=1)

            class_index = scores.argmax(dim=1).item()
            confidence = probabilities[0, class_index].item()

            # Backpropagate the predicted class score
            scores[0, class_index].backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Could not capture activations or gradients.")

        # Exclude the CLS token; retain image patch tokens
        activations = self.activations[:, 1:, :]
        gradients = self.gradients[:, 1:, :]

        # Average gradients across feature dimensions
        weights = gradients.mean(dim=2, keepdim=True)

        # Gradient-weighted patch relevance
        relevance = (weights * activations).sum(dim=2)

        # Keep positive contributions
        relevance = F.relu(relevance)

        # Convert 196 patch scores into a 14x14 map
        heatmap = relevance.reshape(1, 1, 14, 14)

        # Resize to the model input resolution
        heatmap = F.interpolate(
            heatmap,
            size=(224, 224),
            mode="bilinear",
            align_corners=False
        )

        heatmap = heatmap.squeeze().detach().cpu()

        # Normalize to range [0, 1]
        heatmap = heatmap - heatmap.min()
        heatmap = heatmap / (heatmap.max() + 1e-8)

        return {
            "class_index": class_index,
            "confidence": confidence,
            "heatmap": heatmap,
            "input_tensor": input_tensor.detach().cpu()
        }
