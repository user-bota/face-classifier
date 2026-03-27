# Face Classifier (Me vs Not Me)

This project fine-tunes a ResNet18 model to classify whether an input face image is me (pos) or not me (neg) using transfer learning.

## What it does

- Loads a custom face dataset from train/val/test folders
- Applies basic augmentation and normalization during training
- Fine-tunes ResNet18 (ImageNet pretrained) for binary classification
- Uses weighted cross-entropy to reduce the impact of class imbalance
- Evaluates accuracy, precision, recall, F1, and a confusion matrix
- Saves a trained checkpoint used by a Streamlit demo

## Dataset

The dataset is not included in this repository for privacy reasons.

Expected structure:

```text
face_dataset/
  train/
    pos/  # images of me
    neg/  # images of other people
  val/
    pos/
    neg/
  test/
    pos/
    neg/
```

Classes:

- pos: me
- neg: not me

## Model and training

- Backbone: ResNet18 (pretrained on ImageNet)
- Framework: PyTorch / Torchvision
- Loss: weighted cross-entropy
- Optimizer: SGD (lr=0.001, momentum=0.9)
- Scheduler: StepLR

## How to run

### Notebook

Open `face_classifier.ipynb` in Jupyter or Google Colab and run all cells to train, evaluate, and save the checkpoint.

### Streamlit app

Run the app locally:

```bash
streamlit run streamlit-face-classifier.py
```

The app expects a saved model checkpoint (created by the notebook). If your checkpoint is stored in a specific folder (for example `artifacts/`), update the path inside `streamlit-face-classifier.py` if needed.

## Tools

- Python
- PyTorch
- Torchvision
- NumPy
- Matplotlib
- Streamlit

## References

- PyTorch transfer learning tutorial
- ResNet18 (ImageNet pretrained)
- Streamlit documentation
