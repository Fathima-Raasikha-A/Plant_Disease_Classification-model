# Plant Disease Classification

A Streamlit application that predicts plant leaf diseases from uploaded images using a custom PyTorch convolutional neural network.

## Features

- Supports JPG, JPEG, and PNG leaf images.
- Classifies 38 plant health and disease categories.
- Displays the uploaded image, predicted class, and confidence score.
- Includes the training notebook and trained model checkpoint.

## Project Files

- `app.py` - Streamlit application and model definition.
- `Plant_disease_classification.ipynb` - Training and experimentation notebook.
- `plant_disease_cnn_batch64_epoch10.pth` - Trained PyTorch model weights.

## Requirements

- Python 3.9 or newer
- PyTorch
- Torchvision
- Streamlit
- Pillow

Install the dependencies with:

```bash
pip install streamlit torch torchvision pillow
```

## Run the App

From this project directory, run:

```bash
streamlit run app.py
```

Then open the local URL shown by Streamlit and upload a plant leaf image.

## Model Details

The classifier uses a three-block convolutional feature extractor followed by fully connected layers. Input images are resized to `128 x 128` pixels and normalized using ImageNet mean and standard deviation values. The model predicts one of 38 classes covering apple, blueberry, cherry, corn, grape, orange, peach, pepper, potato, raspberry, soybean, squash, strawberry, and tomato leaves.

## Notes

Predictions are intended for demonstration and educational use. They should not replace expert agricultural diagnosis.