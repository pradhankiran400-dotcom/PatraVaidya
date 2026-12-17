import random
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split
from PIL import Image

from src.config import (
    DATA_DIR,
    IMG_SIZE,
    BATCH_SIZE,
    NUM_WORKERS,
    SEED,
    TRAIN_RATIO,
    VAL_RATIO,
    TEST_RATIO,
    IMAGENET_MEAN,
    IMAGENET_STD,
)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_transforms():
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    return train_transform, eval_transform


class LeafDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def create_dataloaders(data_dir=DATA_DIR, batch_size=BATCH_SIZE):
    set_seed()
    full_dataset = datasets.ImageFolder(root=str(data_dir))
    samples = full_dataset.samples
    targets = full_dataset.targets
    class_names = full_dataset.classes

    indices = np.arange(len(samples))
    train_idx, temp_idx, _, temp_targets = train_test_split(
        indices,
        targets,
        test_size=(1.0 - TRAIN_RATIO),
        stratify=targets,
        random_state=SEED,
    )

    val_relative_ratio = VAL_RATIO / (VAL_RATIO + TEST_RATIO)
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=(1.0 - val_relative_ratio),
        stratify=temp_targets,
        random_state=SEED,
    )

    train_transform, eval_transform = get_transforms()

    train_ds = LeafDataset([samples[i] for i in train_idx], transform=train_transform)
    val_ds = LeafDataset([samples[i] for i in val_idx], transform=eval_transform)
    test_ds = LeafDataset([samples[i] for i in test_idx], transform=eval_transform)

    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=NUM_WORKERS, pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS, pin_memory=pin_memory
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS, pin_memory=pin_memory
    )

    return train_loader, val_loader, test_loader, class_names