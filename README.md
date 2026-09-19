# Plant Disease Detection from Leaf Images

A Streamlit application that classifies plant diseases from an uploaded leaf photo, comparing a custom-trained CNN against multiple fine-tuned pretrained models. Built on the New Plant Diseases Dataset.

## Objective

Develop an end-to-end system where a user uploads a photo of a plant leaf and the app predicts the plant species and disease (or confirms the plant is healthy) across 38 categories, using a CNN — and compare a from-scratch model against at least 3 pretrained architectures.

## Dataset

**New Plant Diseases Dataset** (via Kaggle: `vipoooool/new-plant-diseases-dataset`) — 87,867 color images (256×256, resized to 128×128 for training) across **38 classes** spanning 14 plant species (Apple, Corn, Grape, Potato, Tomato, and others), each labeled as either healthy or with a specific disease.

| Split | Images |
|---|---|
| Training | 70,295 |
| Validation | 17,572 |

Classes are reasonably balanced (roughly 400-500 images per class), unlike the heavily imbalanced FER-2013 dataset used in an earlier project.

## Approach

1. Loaded images directly from the dataset's folder structure using `torchvision.datasets.ImageFolder` (each subfolder name, e.g. `Tomato___Late_blight`, becomes the class label automatically)
2. Applied data augmentation to the training set only: random horizontal flip and random rotation (±10 degrees), plus resizing to 128×128 and ImageNet-standard normalization
3. Built and trained a custom CNN from scratch in PyTorch (baseline)
4. Fine-tuned multiple pretrained ImageNet models for comparison, as required by the project brief
5. Evaluated using accuracy, precision, recall, and F1-score per class, plus a confusion matrix

## Model Architecture (Custom CNN)

3 convolutional blocks (32 → 64 → 128 filters, each with ReLU and MaxPooling), followed by a fully connected classifier head (Flatten → Dense(256) → Dropout(0.5) → Dense(38)).

## Results — All Models Compared

| Model | Approach | Val Accuracy |
|---|---|---|
| Custom CNN | Trained from scratch, 10 epochs | 97.27% |
| ResNet18 | Frozen base, only final layer trained | 89.97% |
| **ResNet18** | **Fully fine-tuned (all layers unfrozen)** | **99.61%** |
| VGG16 | Fully fine-tuned (all layers unfrozen) | In progress — 98.50% through epoch 5/10 |
| MobileNetV2 | Fully fine-tuned (all layers unfrozen) | Not yet run |

### The frozen-vs-fine-tuned finding

Initially, ResNet18 was tested with its pretrained layers **frozen** (only training a new final classification layer) — the same transfer-learning approach used in an earlier emotion-detection project. Here it plateaued quickly at **89.97%**, well below the custom CNN's 97.27%, with validation accuracy barely moving over the final several epochs (89.35% → 89.49% → 89.34% → 89.58% → 89.66% → 90.02% → 89.97%) — clear evidence of a hard ceiling, not a training-time issue.

Unfreezing the entire network and fine-tuning all layers (with a reduced learning rate of 0.0001, appropriate for adjusting pretrained weights gently) changed the outcome completely: **99.61%** validation accuracy, reaching 98%+ within a single epoch.

This is a useful, general lesson: **frozen transfer learning only trains a small final layer on top of fixed, generic ImageNet features, while full fine-tuning lets the entire network adapt those features to the specific domain (in this case, leaf textures and disease patterns).** Whether frozen transfer learning is competitive at all appears to depend heavily on how visually similar the target domain is to natural ImageNet photos — a pattern that also showed up in an earlier, different-domain project (facial emotion recognition), where transfer learning could not outperform a from-scratch model on low-resolution grayscale faces, whereas here, properly fine-tuned pretrained models clearly outperformed a from-scratch CNN, since plant leaf images are much closer to natural, ImageNet-like photos.

## The Streamlit App

- Users upload a `.jpg`, `.jpeg`, or `.png` image (validated via Streamlit's `file_uploader` type restriction)
- The image is resized and normalized to match training preprocessing, then passed to the trained model
- The predicted plant/disease class and confidence score are displayed

## Tech Stack

Python, PyTorch, torchvision, Streamlit, scikit-learn, Matplotlib, Seaborn, Kaggle Notebooks (GPU training)

## Key Takeaways

- Built and evaluated a custom CNN baseline (97.27% val accuracy) with data augmentation and dropout preventing overfitting
- Directly demonstrated the difference between frozen and fully fine-tuned transfer learning on the same pretrained model (ResNet18): frozen transfer learning underperformed the custom CNN (89.97%), while full fine-tuning substantially outperformed it (99.61%)
- This result contrasts with an earlier facial-emotion-recognition project, where transfer learning could not beat a from-scratch CNN — together, the two projects suggest transfer learning's effectiveness depends heavily on how close the target domain is to natural, ImageNet-style images, and whether the pretrained layers are allowed to adapt (fine-tuned) rather than kept frozen
- VGG16 and MobileNetV2 fine-tuning are in progress / planned, to complete the brief's requirement of comparing against at least 3 pretrained models
