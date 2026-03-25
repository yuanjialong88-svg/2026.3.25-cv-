"""
数据集加载与预处理
支持 Flowers-102 数据集自动下载、数据增强、CutMix
"""
import os
import numpy as np
import torch
import torchvision.transforms as T
from torchvision.datasets import Flowers102
from torch.utils.data import DataLoader

from src.config import DATASET, DEFAULT_CONFIG


def get_transforms():
    """获取训练和测试的数据变换"""
    train_transform = T.Compose([
        T.RandomResizedCrop(DATASET['image_size']),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        T.ToTensor(),
        T.Normalize(DATASET['mean'], DATASET['std']),
    ])
    test_transform = T.Compose([
        T.Resize(256),
        T.CenterCrop(DATASET['image_size']),
        T.ToTensor(),
        T.Normalize(DATASET['mean'], DATASET['std']),
    ])
    return train_transform, test_transform


def load_datasets(data_dir=None):
    """加载 Flowers-102 数据集（自动下载）"""
    data_dir = data_dir or DEFAULT_CONFIG['data_dir']
    train_tf, test_tf = get_transforms()

    print('Loading Flowers-102 dataset...')
    train_dataset = Flowers102(root=data_dir, split='train', download=True, transform=train_tf)
    val_dataset = Flowers102(root=data_dir, split='val', download=True, transform=test_tf)
    test_dataset = Flowers102(root=data_dir, split='test', download=True, transform=test_tf)

    print(f'  Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}')
    return train_dataset, val_dataset, test_dataset


def get_dataloaders(train_dataset, val_dataset, test_dataset, batch_size=None, num_workers=None):
    """构建 DataLoader"""
    bs = batch_size or DEFAULT_CONFIG['batch_size']
    nw = num_workers or DEFAULT_CONFIG['num_workers']

    train_loader = DataLoader(train_dataset, batch_size=bs, shuffle=True,
                              num_workers=nw, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False,
                            num_workers=nw, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False,
                             num_workers=nw, pin_memory=True)
    return train_loader, val_loader, test_loader


def get_raw_dataset(data_dir=None):
    """获取原始（无变换）数据集，用于可视化"""
    data_dir = data_dir or DEFAULT_CONFIG['data_dir']
    return Flowers102(root=data_dir, split='test', download=True)


# ===== CutMix =====
def cutmix_data(x, y, alpha=1.0):
    """CutMix 数据增强"""
    if alpha <= 0:
        return x, y, y, 1.0
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)

    y_a, y_b = y, y[index]

    _, _, H, W = x.shape
    cut_rat = np.sqrt(1.0 - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    cx = np.random.randint(W)
    cy = np.random.randint(H)

    x1 = np.clip(cx - cut_w // 2, 0, W)
    y1 = np.clip(cy - cut_h // 2, 0, H)
    x2 = np.clip(cx + cut_w // 2, 0, W)
    y2 = np.clip(cy + cut_h // 2, 0, H)

    x_mixed = x.clone()
    x_mixed[:, :, y1:y2, x1:x2] = x[index, :, y1:y2, x1:x2]
    lam = 1 - (x2 - x1) * (y2 - y1) / (W * H)

    return x_mixed, y_a, y_b, lam
