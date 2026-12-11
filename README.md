# Image Classification using a Convolutional Neural Network (CNN)

A CNN built with TensorFlow/Keras that classifies pet images as **cats** or **dogs**, as a basis for automated animal identification.

## Objective

Build, train, and evaluate a CNN for binary image classification, and analyze its performance with accuracy, precision, recall, F1-score, a confusion matrix, and training curves.

## Dataset

- **Source:** [Kaggle: Dog and Cat Classification Dataset](https://www.kaggle.com/datasets/bhavikjikadara/dog-and-cat-classification-dataset)
- **Size:** 24,998 valid RGB images (12,499 cats and 12,499 dogs), a perfectly balanced dataset
- **Target:** binary label (cat or dog)

## Methodology

### 1. Data Understanding
Inspected the class balance and visualized sample images.

### 2. Preprocessing
- Filtered out unreadable or corrupted image files.
- Resized all images to 128 x 128 pixels.
- Normalized pixel values to [0, 1].
- Made a stratified 80/20 split: 19,998 training and 5,000 test images.
- Created batched image generators with `ImageDataGenerator`.

### 3. CNN Architecture

| Layer | Type | Output Shape | Parameters |
|---|---|---|---|
| `conv2d` | Conv2D (32 filters, 3x3, ReLU) | (126, 126, 32) | 896 |
| `max_pooling2d` | MaxPooling2D (2x2) | (63, 63, 32) | 0 |
| `conv2d_1` | Conv2D (64 filters, 3x3, ReLU) | (61, 61, 64) | 18,496 |
| `max_pooling2d_1` | MaxPooling2D (2x2) | (30, 30, 64) | 0 |
| `conv2d_2` | Conv2D (128 filters, 3x3, ReLU) | (28, 28, 128) | 73,856 |
| `max_pooling2d_2` | MaxPooling2D (2x2) | (14, 14, 128) | 0 |
| `flatten` | Flatten | (25,088) | 0 |
| `dense` | Dense (128 units, ReLU) | (128) | 3,211,392 |
| `dense_1` | Dense (1 unit, Sigmoid) | (1) | 129 |

Total trainable parameters: **3,304,769**. Most of them (about 97%) are in the first dense layer after flattening.

### 4. Compilation and Training
- **Optimizer:** Adam
- **Loss function:** Binary crossentropy
- **Epochs:** 10

### 5. Evaluation
Test accuracy and loss, precision, recall, F1-score, confusion matrix, and accuracy/loss curves per epoch.

## Results

| Metric | Value |
|---|---|
| Test accuracy | 85.20% |
| Test loss | 0.7194 |
| Precision | 84.43% |
| Recall | 86.32% |
| F1-score | 85.36% |

<!-- Add your plots: accuracy/loss curves and confusion matrix -->

## Key Takeaways

- A simple three-block CNN reaches about 85% accuracy on cat vs. dog images without pretrained weights.
- Precision and recall are close to each other, so the model is not strongly biased toward either class, which fits the balanced dataset.

## Limitations

- **Likely overfitting.** The test loss (0.72) is high relative to the test accuracy, which often means the model has become overconfident on the training data. The accuracy and loss curves should be checked for a widening gap between training and test performance.
- **No regularization or augmentation.** The model has no dropout or data augmentation, and the large dense layer holds most of the parameters.
- **Small input size.** Resizing to 128 x 128 loses detail that could help separate similar-looking breeds.

## Future Work

- Add data augmentation (flips, rotations, zoom) and dropout layers to improve generalization.
- Add early stopping and a separate validation set.
- Use transfer learning with a pretrained network such as MobileNetV2 or ResNet, which usually gives a large accuracy gain on this task.
- Inspect misclassified images to understand the model's failure cases.

## Tech Stack

Python, TensorFlow/Keras, NumPy, pandas, scikit-learn, Pillow, Matplotlib, Seaborn

## How to Run

```bash
git clone <repository-url>
cd <repository-folder>
pip install tensorflow pandas numpy scikit-learn pillow matplotlib seaborn
jupyter notebook
```

Download the dataset from the Kaggle link above and place it in the project folder before running the notebook.
