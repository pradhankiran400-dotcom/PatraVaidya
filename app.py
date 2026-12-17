from pathlib import Path
import spaces
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import gradio as gr

CHECKPOINT_PATH = Path("checkpoints/best_efficientnet.pt")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

eval_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def format_class_name(raw_name: str) -> str:
    return raw_name.replace("___", " — ").replace("__", " — ").replace("_", " ").strip()


def load_model():
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    class_names = checkpoint["class_names"]

    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, len(class_names))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, class_names


model, CLASS_NAMES = load_model()


@spaces.GPU
def predict_leaf(image: Image.Image):
    if image is None:
        return {}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    image = image.convert("RGB")
    tensor = eval_transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().tolist()

    if max(probs) < 0.75:
        return {"Not a valid leaf image (Low confidence)": 1.0}

    return {
        format_class_name(cls_name): float(prob)
        for cls_name, prob in zip(CLASS_NAMES, probs)
    }


dark_css = """
body, .gradio-container { background-color: #0b0f19 !important; color: #e5e7eb !important; }
"""

demo = gr.Interface(
    fn=predict_leaf,
    inputs=gr.Image(type="pil", label="Upload Leaf Image"),
    outputs=gr.Label(num_top_classes=3, label="Top-3 Disease Predictions"),
    title="PatraVaidya — Plant Disease Classifier",
    description=(
        "Fine-tuned **EfficientNet-B0** (2-Stage Transfer Learning) trained on PlantVillage (15 classes). "
        "Achieves **98.55% Test Accuracy** and **0.9828 Macro F1** on 3,096 unseen leaf images."
    ),
    css=dark_css,
)

if __name__ == "__main__":
    demo.launch()