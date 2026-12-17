import argparse
import json
import time
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from tqdm import tqdm

from src.config import CHECKPOINT_DIR, OUTPUT_DIR, DEVICE
from src.dataset import create_dataloaders
from src.models import CustomLeafCNN, build_efficientnet_b0, unfreeze_efficientnet_blocks


def run_epoch(model, loader, criterion, optimizer=None, scaler=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    running_loss = 0.0
    all_preds, all_labels = [], []

    loop = tqdm(loader, leave=False, desc="Train" if is_train else "Val")
    with torch.set_grad_enabled(is_train):
        for images, labels in loop:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            if is_train:
                optimizer.zero_grad()

            with torch.amp.autocast(device_type=DEVICE.type, enabled=(DEVICE.type == "cuda")):
                outputs = model(images)
                loss = criterion(outputs, labels)

            if is_train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    epoch_loss = running_loss / len(loader.dataset)
    correct = sum(p == y for p, y in zip(all_preds, all_labels))
    epoch_acc = correct / len(all_labels)
    epoch_f1 = f1_score(all_labels, all_preds, average="macro")
    return epoch_loss, epoch_acc, epoch_f1


def train_model(model_name: str, epochs: int):
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, _, class_names = create_dataloaders()
    num_classes = len(class_names)
    print(f"Device: {DEVICE} | Model: {model_name} | Classes: {num_classes}")

    if model_name == "custom":
        model = CustomLeafCNN(num_classes=num_classes).to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    else:
        model = build_efficientnet_b0(num_classes=num_classes, freeze_backbone=True).to(DEVICE)
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3, weight_decay=1e-4
        )
        scheduler = None

    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    best_val_f1 = 0.0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_f1": []}
    checkpoint_path = CHECKPOINT_DIR / f"best_{model_name}.pt"

    stage1_epochs = min(3, epochs // 2) if model_name == "efficientnet" else 0
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        if model_name == "efficientnet" and epoch == stage1_epochs + 1:
            print("Unfreezing last 3 EfficientNet blocks for Stage 2 fine-tuning...")
            unfreeze_efficientnet_blocks(model, last_n_blocks=3)
            optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4, weight_decay=1e-4
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, epochs - stage1_epochs)
            )

        train_loss, train_acc, _ = run_epoch(model, train_loader, criterion, optimizer, scaler)
        val_loss, val_acc, val_f1 = run_epoch(model, val_loader, criterion)

        if scheduler is not None:
            scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, Macro F1: {val_f1:.4f}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(
                {
                    "model_name": model_name,
                    "state_dict": model.state_dict(),
                    "class_names": class_names,
                    "val_f1": best_val_f1,
                },
                checkpoint_path,
            )

    elapsed = (time.time() - start_time) / 60
    print(f"Done in {elapsed:.1f} min | Best Val Macro F1: {best_val_f1:.4f}")

    with open(OUTPUT_DIR / f"{model_name}_history.json", "w") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, choices=["custom", "efficientnet"], required=True)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    train_model(args.model, args.epochs)