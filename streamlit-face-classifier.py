from pathlib import Path

import streamlit as st
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

st.set_page_config(page_title="Face Classifier (Transfer Learning)", layout="centered")
st.title("Is This the Target Person?")

MODEL_PATH = Path("artifacts/person_classifier_resnet18.pt")
THRESHOLD = 0.85

inference_tfms = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


@st.cache_resource
def load_model_bundle(model_path: Path):
    """Load checkpoint and rebuild the torchvision model architecture."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found at {model_path}. Train and save from notebook first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location=device)
    class_names = checkpoint["class_names"]
    state_dict = checkpoint["model_state_dict"]

    model = models.resnet18(weights=None)
    in_features = model.fc.in_features

    # support both saved head styles: fc linear or fc dropout+linear
    if "fc.1.weight" in state_dict:
        model.fc = nn.Sequential(
            nn.Dropout(p=0.25),
            nn.Linear(in_features, len(class_names)),
        )
    else:
        model.fc = nn.Linear(in_features, len(class_names))

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model, class_names, device


try:
    model, class_names, device = load_model_bundle(MODEL_PATH)
except Exception as exc:
    st.error(str(exc))
    st.stop()

# pick target class automatically from common names
for candidate in ["target_person", "positive", "pos"]:
    if candidate in class_names:
        target_label = candidate
        break
else:
    target_label = class_names[0]

st.markdown(
    "Upload a face image. The app will tell you if it matches the target person."
)

uploaded = st.file_uploader("Upload JPG or PNG", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    # run one-image inference
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded image", use_column_width=True)

    x = inference_tfms(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
    target_prob = float(probs[class_names.index(target_label)])

    st.subheader("Result")
    # if target probability passes threshold, say yes
    if target_prob >= THRESHOLD:
        st.write("Yeah, this is the target person!")
    else:
        st.write("No, this is not the target person.")

    st.markdown(f"**Confidence:** {target_prob:.2%}")