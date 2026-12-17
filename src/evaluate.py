import json
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

from src.config import CHECKPOINT_DIR, OUTPUT_DIR, DEVICE, IMAGENET_MEAN, IMAGENET_STD
from src.dataset import create_dataloaders
from src.models import CustomLeafCNN, build_efficientnet_b0

plt.style.use("dark_background")


def denormalize(tensor):
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = tensor.cpu() * std + mean
    return img.clamp(0, 1).permute(1, 2, 0).numpy()


def load_model(model_name: str, num_classes: int):
    ckpt_path = CHECKPOINT_DIR / f"best_{model_name}.pt"
    checkpoint = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)

    if model_name == "custom":
        model = CustomLeafCNN(num_classes=num_classes)
    else:
        model = build_efficientnet_b0(num_classes=num_classes, freeze_backbone=False)

    model.load_state_dict(checkpoint["state_dict"])
    model.to(DEVICE)
    model.eval()
    return model


def save_confusion_matrix(y_true, y_pred, class_names, model_name: str):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="viridis",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=False,
    )
    plt.title(f"Confusion Matrix — {model_name.upper()} (Test Set)", fontsize=14, pad=12)
    plt.xlabel("Predicted", fontsize=11)
    plt.ylabel("Actual", fontsize=11)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{model_name}_confusion_matrix.png", dpi=200)
    plt.close()


def save_failure_grid(failures, class_names, model_name: str, max_images: int = 9):
    if not failures:
        return

    count = min(len(failures), max_images)
    cols = 3
    rows = (count + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12, 4 * rows))
    axes = np.array(axes).reshape(-1)

    for i in range(len(axes)):
        axes[i].axis("off")
        if i < count:
            img_tensor, true_idx, pred_idx, conf = failures[i]
            axes[i].imshow(denormalize(img_tensor))
            axes[i].set_title(
                f"True: {class_names[true_idx]}\nPred: {class_names[pred_idx]} ({conf:.1%})",
                fontsize=8,
                color="#ff6b6b",
            )

    plt.suptitle(f"Misclassified Examples — {model_name.upper()}", fontsize=14, y=0.99)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{model_name}_failures.png", dpi=200)
    plt.close()


def plot_training_curves():
    custom_path = OUTPUT_DIR / "custom_history.json"
    eff_path = OUTPUT_DIR / "efficientnet_history.json"
    if not (custom_path.exists() and eff_path.exists()):
        return

    with open(custom_path) as f:
        c_hist = json.load(f)
    with open(eff_path) as f:
        e_hist = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(c_hist["val_loss"], label="Custom CNN (Val Loss)", marker="o")
    axes[0].plot(e_hist["val_loss"], label="EfficientNet-B0 (Val Loss)", marker="s")
    axes[0].set_title("Validation Loss Comparison")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(c_hist["val_f1"], label="Custom CNN (Val Macro F1)", marker="o")
    axes[1].plot(e_hist["val_f1"], label="EfficientNet-B0 (Val Macro F1)", marker="s")
    axes[1].set_title("Validation Macro F1 Comparison")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro F1")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "training_curves.png", dpi=200)
    plt.close()


def evaluate_model(model_name: str, test_loader, class_names):
    model = load_model(model_name, len(class_names))
    all_preds, all_labels = [], []
    failures = []

    with torch.no_grad():
        for images, labels in test_loader:
            images_gpu = images.to(DEVICE, non_blocking=True)
            outputs = model(images_gpu)
            probs = F.softmax(outputs, dim=1)
            confs, preds = probs.max(dim=1)

            preds_cpu = preds.cpu()
            confs_cpu = confs.cpu()

            all_preds.extend(preds_cpu.tolist())
            all_labels.extend(labels.tolist())

            for img, y_true, y_pred, conf in zip(images, labels, preds_cpu, confs_cpu):
                if y_true != y_pred and len(failures) < 9:
                    failures.append((img, y_true.item(), y_pred.item(), conf.item()))

    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    report = classification_report(all_labels, all_preds, target_names=class_names, digits=4)

    with open(OUTPUT_DIR / f"{model_name}_test_report.txt", "w") as f:
        f.write(f"Model: {model_name}\nTest Accuracy: {acc:.4f}\nTest Macro F1: {macro_f1:.4f}\n\n")
        f.write(report)

    save_confusion_matrix(all_labels, all_preds, class_names, model_name)
    save_failure_grid(failures, class_names, model_name)

    return acc, macro_f1, len(failures)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _, _, test_loader, class_names = create_dataloaders()

    print(f"Evaluating on {len(test_loader.dataset)} unseen test images...\n")
    results = {}

    for name in ["custom", "efficientnet"]:
        ckpt = CHECKPOINT_DIR / f"best_{name}.pt"
        if not ckpt.exists():
            print(f"Skipping {name} (checkpoint not found)")
            continue
        acc, f1, _ = evaluate_model(name, test_loader, class_names)
        results[name] = (acc, f1)

    plot_training_curves()

    print("=" * 52)
    print(f"{'Model':<18} | {'Test Accuracy':<14} | {'Test Macro F1':<14}")
    print("-" * 52)
    for name, (acc, f1) in results.items():
        print(f"{name:<18} | {acc * 100:>12.2f}% | {f1:>14.4f}")
    print("=" * 52)
    print(f"\nAll plots & reports saved in: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()