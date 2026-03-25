"""
模型定义
包含：基线模型构建、注意力模块（SE/CBAM/ECA）、ResNet注意力插入
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

from src.config import DATASET


NUM_CLASSES = DATASET['num_classes']


# ============================================================
#  基线模型构建
# ============================================================

def build_baseline_model(name, device='cpu'):
    """构建预训练基线模型"""
    if name == 'vgg16':
        m = models.vgg16(weights='IMAGENET1K_V1')
        m.classifier[6] = nn.Linear(4096, NUM_CLASSES)
    elif name == 'resnet18':
        m = models.resnet18(weights='IMAGENET1K_V1')
        m.fc = nn.Linear(m.fc.in_features, NUM_CLASSES)
    elif name == 'resnet34':
        m = models.resnet34(weights='IMAGENET1K_V1')
        m.fc = nn.Linear(m.fc.in_features, NUM_CLASSES)
    elif name == 'resnet50':
        m = models.resnet50(weights='IMAGENET1K_V1')
        m.fc = nn.Linear(m.fc.in_features, NUM_CLASSES)
    else:
        raise ValueError(f'Unknown model: {name}')
    return m.to(device)


# ============================================================
#  注意力模块
# ============================================================

class SEBlock(nn.Module):
    """Squeeze-and-Excitation Block"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.squeeze(x).view(b, c)
        y = self.excitation(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class ChannelAttention(nn.Module):
    """CBAM - Channel Attention"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
        )

    def forward(self, x):
        b, c = x.size(0), x.size(1)
        avg_out = self.mlp(self.avg_pool(x).view(b, c))
        max_out = self.mlp(self.max_pool(x).view(b, c))
        return torch.sigmoid(avg_out + max_out).view(b, c, 1, 1)


class SpatialAttention(nn.Module):
    """CBAM - Spatial Attention"""
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        avg_out = x.mean(dim=1, keepdim=True)
        max_out = x.max(dim=1, keepdim=True)[0]
        return torch.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))


class CBAM(nn.Module):
    """Convolutional Block Attention Module"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.channel_att = ChannelAttention(channels, reduction)
        self.spatial_att = SpatialAttention()

    def forward(self, x):
        x = x * self.channel_att(x)
        x = x * self.spatial_att(x)
        return x


class ECABlock(nn.Module):
    """Efficient Channel Attention"""
    def __init__(self, channels, gamma=2, b=1):
        super().__init__()
        t = int(abs((math.log2(channels) + b) / gamma))
        k = t if t % 2 else t + 1
        k = max(k, 3)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)

    def forward(self, x):
        y = self.avg_pool(x).squeeze(-1).transpose(-1, -2)
        y = self.conv(y).transpose(-1, -2).unsqueeze(-1)
        return x * torch.sigmoid(y).expand_as(x)


# ============================================================
#  注意力模块插入 ResNet-18
# ============================================================

ATTENTION_MODULES = {
    'SE': (SEBlock, {'reduction': 16}),
    'CBAM': (CBAM, {'reduction': 16}),
    'ECA': (ECABlock, {}),
}


def build_resnet18_with_attention(attention_name=None, device='cpu'):
    """构建带注意力模块的 ResNet-18"""
    model = models.resnet18(weights='IMAGENET1K_V1')
    model.fc = nn.Linear(512, NUM_CLASSES)

    if attention_name is None or attention_name == 'Baseline':
        return model.to(device)

    if attention_name not in ATTENTION_MODULES:
        raise ValueError(f'Unknown attention: {attention_name}. Choose from {list(ATTENTION_MODULES.keys())}')

    cls, kwargs = ATTENTION_MODULES[attention_name]

    for layer_name in ['layer1', 'layer2', 'layer3', 'layer4']:
        for block in getattr(model, layer_name):
            ch = block.conv2.out_channels
            block.attention = cls(ch, **kwargs)

            def make_forward(blk):
                bn1, conv1 = blk.bn1, blk.conv1
                bn2, conv2 = blk.bn2, blk.conv2
                downsample, attention = blk.downsample, blk.attention

                def forward(x):
                    identity = x
                    out = F.relu(bn1(conv1(x)))
                    out = bn2(conv2(out))
                    out = attention(out)
                    if downsample is not None:
                        identity = downsample(x)
                    return F.relu(out + identity)
                return forward

            block.forward = make_forward(block)

    return model.to(device)


def count_params(model):
    """计算模型参数量"""
    return sum(p.numel() for p in model.parameters())
