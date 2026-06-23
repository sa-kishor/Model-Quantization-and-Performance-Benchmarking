"""
Model loader for quantization benchmarking.
Supports ResNet18/50, MobileNetV2, EfficientNet-B0 with pretrained ImageNet weights.
"""

import logging
import os
from typing import Optional, Tuple, Dict, Any

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader, Subset
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

SUPPORTED_MODELS = {
    'resnet18': models.resnet18,
    'resnet50': models.resnet50,
    'mobilenet_v2': models.mobilenet_v2,
    'efficientnet_b0': models.efficientnet_b0,
}


class ModelLoader:
    """Loads and prepares PyTorch models for quantization benchmarking."""

    def __init__(self, model_name: str = 'resnet18', pretrained: bool = True):
        """
        Args:
            model_name: Architecture to load. One of resnet18, resnet50, mobilenet_v2, efficientnet_b0.
            pretrained: Whether to download ImageNet pretrained weights.
        """
        if model_name not in SUPPORTED_MODELS:
            raise ValueError(f"Unsupported model '{model_name}'. Choose from: {list(SUPPORTED_MODELS.keys())}")

        self.model_name = model_name
        self.pretrained = pretrained
        self.model: Optional[nn.Module] = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info("ModelLoader initialised | model=%s pretrained=%s device=%s", model_name, pretrained, self.device)

    def load_model(self) -> nn.Module:
        """Download/load the requested architecture with pretrained weights."""
        logger.info("Loading %s (pretrained=%s)…", self.model_name, self.pretrained)
        weights = 'DEFAULT' if self.pretrained else None
        self.model = SUPPORTED_MODELS[self.model_name](weights=weights)
        self.model = self.model.to(self.device)
        self.freeze_model()
        param_count = sum(p.numel() for p in self.model.parameters())
        logger.info("Model loaded | parameters=%.2fM", param_count / 1e6)
        return self.model

    def load_test_dataset(
        self,
        data_dir: str = './data',
        num_samples: int = 1000,
        batch_size: int = 32,
    ) -> DataLoader:
        """
        Return a DataLoader over `num_samples` ImageNet validation images.

        Falls back to synthetic random tensors when the real dataset is unavailable
        (common in CI / dev environments without the full ImageNet archive).
        """
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        val_dir = os.path.join(data_dir, 'val')
        if os.path.isdir(val_dir):
            logger.info("Loading ImageNet validation set from %s", val_dir)
            dataset = datasets.ImageFolder(val_dir, transform=transform)
            indices = np.random.choice(len(dataset), min(num_samples, len(dataset)), replace=False)
            dataset = Subset(dataset, indices.tolist())
        else:
            logger.warning("ImageNet val dir not found at %s — using synthetic data (%d samples)", val_dir, num_samples)
            dataset = _SyntheticDataset(num_samples=num_samples, num_classes=1000)

        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)
        logger.info("Dataset ready | samples=%d batch_size=%d", num_samples, batch_size)
        return loader

    def get_model_info(self) -> Dict[str, Any]:
        """Return architecture metadata: parameter count and disk size estimate."""
        if self.model is None:
            raise RuntimeError("Call load_model() before get_model_info().")

        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        size_mb = total_params * 4 / (1024 ** 2)  # FP32 — 4 bytes per param

        info = {
            'model_name': self.model_name,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'size_mb': round(size_mb, 2),
            'device': str(self.device),
            'pretrained': self.pretrained,
        }
        logger.info("Model info: %s", info)
        return info

    def freeze_model(self) -> nn.Module:
        """Set model to eval mode and disable gradient computation."""
        if self.model is None:
            raise RuntimeError("Call load_model() before freeze_model().")
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        logger.info("Model frozen and set to eval mode.")
        return self.model

    def get_sample_input(self, batch_size: int = 1) -> torch.Tensor:
        """Return a random input tensor matching the model's expected shape."""
        return torch.randn(batch_size, 3, 224, 224).to(self.device)


class _SyntheticDataset(torch.utils.data.Dataset):
    """Lightweight synthetic dataset used when ImageNet is not available."""

    def __init__(self, num_samples: int = 1000, num_classes: int = 1000):
        self.num_samples = num_samples
        self.num_classes = num_classes
        torch.manual_seed(42)
        self.images = torch.randn(num_samples, 3, 224, 224)
        self.labels = torch.randint(0, num_classes, (num_samples,))

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        return self.images[idx], int(self.labels[idx])
