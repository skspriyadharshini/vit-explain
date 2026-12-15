# ViT-Explain: Visual Explainability for Vision Transformers

A PyTorch-based image classification and visual explainability project using a pretrained Vision Transformer (ViT-B/16). The project generates gradient-based patch attribution maps to help visualize which image regions contribute to a model's predicted class.

## 1. Project Overview

Deep learning models can make accurate predictions, but understanding the reasons behind those predictions is important.

This project explores visual explainability for Vision Transformers by:

- Classifying an input image using a pretrained Vision Transformer.
- Computing gradient-based relevance scores for image patches.
- Generating a heatmap that highlights influential image regions.
- Overlaying the heatmap on the model's input image.
- Performing a patch occlusion experiment to examine the relevance map.

The implementation uses PyTorch and Torchvision without relying on existing Grad-CAM or model-interpretability libraries.

## 2. Model Details

- **Architecture:** Vision Transformer (ViT-B/16)
- **Framework:** PyTorch
- **Pretrained weights:** Torchvision ImageNet-1K weights
- **Input resolution:** 224 × 224 pixels
- **Patch size:** 16 × 16 pixels
- **Number of image patches:** 196 (14 × 14)
- **Classification categories:** 1,000 ImageNet classes

The pretrained model is used for inference; this project does not train or fine-tune the model.

## 3. Explainability Approach

This project implements a custom gradient-based patch attribution approach inspired by the general idea of gradient-weighted activation methods.

### Implementation steps

1. Load the pretrained ViT-B/16 model and set it to evaluation mode.
2. Register forward and backward hooks on the LayerNorm module (`ln_1`) of the final Transformer encoder block.
3. Pass the preprocessed image through the model and obtain the predicted class.
4. Backpropagate the predicted class score to capture gradients.
5. Exclude the classification (CLS) token and retain the 196 image patch tokens.
6. Average gradients across the feature dimension to obtain patch weights.
7. Multiply the patch activations by their corresponding gradient weights and sum across features.
8. Apply ReLU to retain positive relevance scores.
9. Reshape the patch scores into a 14 × 14 grid.
10. Upsample the grid to 224 × 224 pixels and normalize it.
11. Overlay the resulting heatmap on the model input image.

### Mathematical description

For patch token \(i\), the relevance score is calculated as:

\[
R_i = \operatorname{ReLU}\left(\sum_c A_{i,c}\,w_{i,c}\right)
\]

where:

- \(A_{i,c}\) represents the activation of feature \(c\) for patch \(i\).
- \(w_{i,c}\) is the mean gradient weight for that patch, averaged across the feature dimension.
- \(R_i\) is the resulting patch relevance score.

The patch scores are reshaped into a spatial grid and upsampled to create the final heatmap.

**Important:** This is a custom gradient-weighted token attribution method adapted to Vision Transformer representations. It is not the original CNN Grad-CAM algorithm, and the resulting heatmap is an approximate explanation rather than a guaranteed causal explanation.

## 4. Validation Strategy

A patch occlusion experiment is included as a simple sanity check.

The experiment:

1. Records the original predicted class score.
2. Identifies the top 20% most relevant patches from the attribution map.
3. Masks those patches and measures the change in the predicted class score.
4. Masks an equal number of randomly selected patches and measures the score change again.
5. Compares the two score drops.

A larger score drop after masking the highly ranked patches than after masking random patches provides supporting evidence that the attribution map identifies influential regions.

This experiment is a useful diagnostic, not a formal proof of explanation correctness. Results can vary depending on the image and masking strategy.

## 5. Project Structure

```text
vit-explain/
│
├── src/
│   ├── explainer.py
│   ├── visualization.py
│   └── validation.py
│
├── images/
│   └── (Place input images here)
│
├── outputs/
│   └── (Generated explanation images are saved here)
│
├── tests/
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 6. Installation

### Prerequisites

- Python 3.10 or a compatible Python version
- pip
- Internet connection for downloading pretrained model weights on the first run

### Step 1: Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/vit-explain.git
cd vit-explain
```

Replace `YOUR_USERNAME` with your GitHub username.

### Step 2: Create a virtual environment

**Windows PowerShell:**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### Step 3: Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 7. Running the Project

Place an image inside the `images/` directory.

For example:

```text
images/cat.jpg
```

Run the following command from the project root:

```bash
python main.py --image images/cat.jpg
```

You can also try other images:

```bash
python main.py --image images/dog.jpg
```

The program prints the predicted ImageNet class and its confidence, generates a visualization, and performs the patch occlusion validation.

The generated visualization is saved in the `outputs/` directory.

For example:

```text
outputs/cat_explanation.png
```

The first run may take longer because the pretrained model weights need to be downloaded.

## 8. Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Matplotlib
- Pillow

## 9. Assumptions and Limitations

- The model uses ImageNet-1K pretrained weights and recognizes the categories represented in that dataset.
- Input images are converted to RGB and preprocessed using the transformations associated with the pretrained weights.
- The explanation is based on gradients and token activations from the final Transformer encoder block.
- The heatmap represents approximate positive gradient-weighted patch relevance.
- The method does not guarantee that highlighted regions are the sole reasons for a prediction.
- The occlusion experiment is a diagnostic comparison and can be affected by the masking strategy.
- The model is not fine-tuned on a custom dataset.

## 10. Conclusion

ViT-Explain demonstrates a custom approach to visual explainability for Vision Transformers using PyTorch. It combines image classification, gradient-based patch attribution, heatmap visualization, and an occlusion-based sanity check to make model predictions easier to inspect.

