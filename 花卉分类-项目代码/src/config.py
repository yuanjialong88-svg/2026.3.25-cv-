"""
项目配置文件
包含数据集参数、模型超参数、训练参数等
"""

# ===== 数据集配置 =====
DATASET = {
    'name': 'Flowers-102',
    'num_classes': 102,
    'train_size': 1020,
    'val_size': 1020,
    'test_size': 6149,
    'image_size': 224,
    'mean': [0.485, 0.456, 0.406],
    'std': [0.229, 0.224, 0.225],
}

# ===== 默认训练配置 =====
DEFAULT_CONFIG = {
    'seed': 42,
    'epochs': 50,
    'batch_size': 32,
    'lr': 0.01,
    'momentum': 0.9,
    'weight_decay': 5e-4,
    'scheduler': 'cosine',
    'eta_min': 1e-6,
    'num_workers': 4,
    'grad_clip': 5.0,
    'save_dir': 'results/',
    'data_dir': './data',
}

# ===== 基线实验配置 =====
BASELINE_MODELS = {
    'VGG16': 'vgg16',
    'ResNet18': 'resnet18',
    'ResNet34': 'resnet34',
    'ResNet50': 'resnet50',
}

# ===== 注意力消融实验配置 =====
ATTENTION_CONFIG = {
    'backbone': 'resnet18',
    'warmup_epochs': 3,
    'warmup_start_lr': 1e-4,
    'label_smoothing': 0.1,
    'cutmix_alpha': 1.0,
    'modules': ['Baseline', 'SE', 'CBAM', 'ECA'],
}

# ===== GradCAM配置 =====
GRADCAM_CONFIG = {
    'target_layer': 'layer4',
    'num_samples': 8,
    'sample_indices': [0, 100, 300, 500, 800, 1200, 2000, 3000],
    'focus_threshold': 0.5,
}

# ===== 可视化颜色 =====
COLORS = {
    'VGG16': '#C44E52',
    'ResNet18': '#4C72B0',
    'ResNet34': '#55A868',
    'ResNet50': '#E5AE38',
    'Baseline': '#C44E52',
    'SE': '#4C72B0',
    'CBAM': '#55A868',
    'ECA': '#E5AE38',
}
