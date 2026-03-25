"""
可视化工具函数
包含：训练曲线、指标柱状图、混淆矩阵、GradCAM图、聚焦度分析
所有图表使用英文标注，避免中文字体问题
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

from src.config import COLORS

plt.rcParams['axes.unicode_minus'] = False


def _save_fig(fig, path):
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {path}')


# ============================================================
#  数据集样本展示
# ============================================================

def plot_sample_images(data_dir, save_dir):
    """展示 Flowers-102 样本"""
    from torchvision.datasets import Flowers102
    raw = Flowers102(root=data_dir, split='train', download=False)

    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    for i in range(10):
        img, label = raw[i * 100]
        ax = axes[i // 5, i % 5]
        ax.imshow(img)
        ax.set_title(f'Class {label}', fontsize=11)
        ax.axis('off')
    fig.suptitle('Flowers-102 Samples', fontsize=14, fontweight='bold')
    fig.tight_layout()
    _save_fig(fig, os.path.join(save_dir, 'flowers102_samples.png'))


# ============================================================
#  Stage 1: 基线模型可视化
# ============================================================

def plot_baseline_training_curves(results, epochs, save_dir):
    """基线模型训练曲线（Loss / Train Acc / Val Acc）"""
    fig, axes = plt.subplots(1, 3, figsize=(20, 5))
    x = range(1, epochs + 1)

    for name, r in results.items():
        c = COLORS.get(name, '#888')
        axes[0].plot(x, r['train_losses'], label=name, color=c, linewidth=2)
        axes[1].plot(x, [a * 100 for a in r['train_accs']], label=name, color=c, linewidth=2)
        axes[2].plot(x, [a * 100 for a in r['val_accs']],
                     label=f'{name} ({r["best_val_acc"]*100:.1f}%)', color=c, linewidth=2)

    axes[0].set(xlabel='Epoch', ylabel='Loss', title='Training Loss')
    axes[1].set(xlabel='Epoch', ylabel='Accuracy (%)', title='Train Accuracy')
    axes[2].set(xlabel='Epoch', ylabel='Accuracy (%)', title='Val Accuracy')
    for ax in axes:
        ax.legend()
        ax.grid(True, alpha=0.3)

    fig.suptitle('Baseline Models — Training Curves', fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    _save_fig(fig, os.path.join(save_dir, 'baseline_training_curves.png'))


def plot_baseline_metrics_bar(results, save_dir):
    """基线模型 Accuracy/F1 柱状图"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    names = list(results.keys())
    accs = [results[n]['test_acc'] * 100 for n in names]
    f1s = [results[n]['test_f1'] for n in names]
    clrs = [COLORS.get(n, '#888') for n in names]

    bars = axes[0].bar(names, accs, color=clrs, width=0.6)
    for bar, v in zip(bars, accs):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                     f'{v:.2f}%', ha='center', fontsize=10, fontweight='bold')
    axes[0].set(ylabel='Test Accuracy (%)', title='Test Accuracy')
    axes[0].set_ylim(min(accs) - 5, max(accs) + 3)
    axes[0].grid(axis='y', alpha=0.3)

    bars = axes[1].bar(names, f1s, color=clrs, width=0.6)
    for bar, v in zip(bars, f1s):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                     f'{v:.4f}', ha='center', fontsize=10, fontweight='bold')
    axes[1].set(ylabel='Macro F1', title='Macro F1 Score')
    axes[1].set_ylim(min(f1s) - 0.05, max(f1s) + 0.03)
    axes[1].grid(axis='y', alpha=0.3)

    fig.suptitle('Baseline Models — Test Metrics', fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    _save_fig(fig, os.path.join(save_dir, 'baseline_metrics.png'))


def plot_params_vs_accuracy(results, save_dir):
    """参数量 vs 准确率散点图"""
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, r in results.items():
        c = COLORS.get(name, '#888')
        ax.scatter(r['params'] / 1e6, r['test_acc'] * 100, s=200, c=c,
                   zorder=5, edgecolors='white', linewidth=2)
        ax.annotate(f'{name}\n{r["test_acc"]*100:.1f}%',
                    (r['params'] / 1e6, r['test_acc'] * 100),
                    textcoords='offset points', xytext=(12, 5), fontsize=10)
    ax.set(xlabel='Params (M)', ylabel='Test Accuracy (%)', title='Params vs Accuracy')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save_fig(fig, os.path.join(save_dir, 'params_vs_accuracy.png'))


def plot_confusion_matrix_heatmap(results, save_dir):
    """最优模型混淆矩阵（前20类）"""
    best_name = max(results, key=lambda k: results[k]['test_acc'])
    preds = results[best_name]['test_preds']
    labels = results[best_name]['test_labels']
    cm = confusion_matrix(labels, preds)
    cm20 = cm[:20, :20]

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm20, annot=True, fmt='d', cmap='Blues', ax=ax, cbar_kws={'shrink': 0.8})
    ax.set(xlabel='Predicted', ylabel='True',
           title=f'{best_name} Confusion Matrix (first 20 classes)')
    fig.tight_layout()
    _save_fig(fig, os.path.join(save_dir, 'confusion_matrix.png'))


# ============================================================
#  Stage 2: 注意力消融可视化
# ============================================================

def plot_attention_training_curves(results, epochs, save_dir):
    """注意力消融训练曲线"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    x = range(1, epochs + 1)

    for name, r in results.items():
        c = COLORS.get(name, '#888')
        lw = 2.5 if name == 'Baseline' else 1.8
        axes[0].plot(x, r['train_losses'], label=name, color=c, linewidth=lw)
        axes[1].plot(x, [a * 100 for a in r['val_accs']],
                     label=f'{name} ({r["best_val_acc"]*100:.1f}%)', color=c, linewidth=lw)

    axes[0].set(xlabel='Epoch', ylabel='Loss', title='Training Loss')
    axes[1].set(xlabel='Epoch', ylabel='Accuracy (%)', title='Val Accuracy')
    for ax in axes:
        ax.legend()
        ax.grid(True, alpha=0.3)

    fig.suptitle('Attention Ablation — Training Curves (ResNet-18)', fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    _save_fig(fig, os.path.join(save_dir, 'attention_training_curves.png'))


def plot_attention_metrics_bar(results, save_dir):
    """注意力消融 Accuracy/F1 柱状图"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    names = list(results.keys())
    accs = [results[n]['test_acc'] * 100 for n in names]
    f1s = [results[n]['test_f1'] for n in names]
    clrs = [COLORS.get(n, '#888') for n in names]

    bars = axes[0].bar(names, accs, color=clrs, width=0.6)
    for bar, v in zip(bars, accs):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                     f'{v:.2f}%', ha='center', fontsize=10, fontweight='bold')
    axes[0].set(ylabel='Test Accuracy (%)', title='Test Accuracy')
    axes[0].set_ylim(min(accs) - 3, max(accs) + 3)
    axes[0].grid(axis='y', alpha=0.3)

    bars = axes[1].bar(names, f1s, color=clrs, width=0.6)
    for bar, v in zip(bars, f1s):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                     f'{v:.4f}', ha='center', fontsize=10, fontweight='bold')
    axes[1].set(ylabel='Macro F1', title='Macro F1 Score')
    axes[1].set_ylim(min(f1s) - 0.03, max(f1s) + 0.03)
    axes[1].grid(axis='y', alpha=0.3)

    fig.suptitle('Attention Ablation — Test Metrics', fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    _save_fig(fig, os.path.join(save_dir, 'attention_metrics.png'))


def plot_attention_efficiency(results, save_dir):
    """注意力模块参数效率图"""
    base_params = results['Baseline']['params'] if 'Baseline' in results else 0
    base_acc = results['Baseline']['test_acc'] if 'Baseline' in results else 0

    fig, ax = plt.subplots(figsize=(8, 6))
    for name, r in results.items():
        c = COLORS.get(name, '#888')
        extra = r['params'] - base_params
        delta = (r['test_acc'] - base_acc) * 100
        ax.scatter(extra, delta, s=200, c=c, zorder=5, edgecolors='white', linewidth=2)
        ax.annotate(f'{name}\n{r["test_acc"]*100:.1f}%', (extra, delta),
                    textcoords='offset points', xytext=(12, 5), fontsize=10)

    ax.set(xlabel='Extra Params', ylabel='Accuracy Gain (%)', title='Parameter Efficiency')
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.3)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save_fig(fig, os.path.join(save_dir, 'attention_efficiency.png'))


# ============================================================
#  Stage 3: GradCAM 可视化
# ============================================================

def plot_gradcam_comparison(raw_imgs, test_labels, loaded_models, all_cams, save_dir):
    """GradCAM 对比大图"""
    ni = len(raw_imgs)
    nm = len(loaded_models)
    model_names = list(loaded_models.keys())

    fig, axes = plt.subplots(ni, nm + 1, figsize=(3.5 * (nm + 1), 3 * ni))

    for i in range(ni):
        axes[i, 0].imshow(raw_imgs[i])
        axes[i, 0].axis('off')
        if i == 0:
            axes[i, 0].set_title('Original', fontsize=12, fontweight='bold')
        axes[i, 0].set_ylabel(f'Class {test_labels[i]}', fontsize=10, rotation=0, labelpad=40)

        for j, mn in enumerate(model_names):
            cam, pred = all_cams[mn][i]
            axes[i, j + 1].imshow(raw_imgs[i])
            axes[i, j + 1].imshow(cam, cmap='jet', alpha=0.5)
            axes[i, j + 1].axis('off')
            if i == 0:
                axes[i, j + 1].set_title(mn, fontsize=12, fontweight='bold')

    fig.suptitle('Grad-CAM Comparison (ResNet-18 layer4)', fontsize=15, fontweight='bold', y=1.01)
    fig.tight_layout()
    _save_fig(fig, os.path.join(save_dir, 'gradcam_comparison.png'))


def plot_gradcam_detail(raw_imgs, test_labels, loaded_models, all_cams, save_dir, idx=0):
    """单张图详细 GradCAM"""
    nm = len(loaded_models)
    model_names = list(loaded_models.keys())

    fig, axes = plt.subplots(2, nm + 1, figsize=(4 * (nm + 1), 8))

    axes[0, 0].imshow(raw_imgs[idx])
    axes[0, 0].set_title('Original', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    axes[1, 0].imshow(raw_imgs[idx], alpha=0.3)
    axes[1, 0].set_title('Faded', fontsize=12)
    axes[1, 0].axis('off')

    for j, mn in enumerate(model_names):
        cam, pred = all_cams[mn][idx]
        axes[0, j + 1].imshow(raw_imgs[idx])
        axes[0, j + 1].imshow(cam, cmap='jet', alpha=0.5)
        axes[0, j + 1].set_title(f'{mn} (pred={pred})', fontsize=12, fontweight='bold')
        axes[0, j + 1].axis('off')
        im = axes[1, j + 1].imshow(cam, cmap='jet')
        axes[1, j + 1].set_title(f'{mn} heatmap', fontsize=12)
        axes[1, j + 1].axis('off')
        plt.colorbar(im, ax=axes[1, j + 1], fraction=0.046, pad=0.04)

    fig.suptitle(f'Grad-CAM Detail (Class {test_labels[idx]})', fontsize=15, fontweight='bold', y=1.02)
    fig.tight_layout()
    _save_fig(fig, os.path.join(save_dir, 'gradcam_detail.png'))


def plot_focus_bar(focus_scores, save_dir):
    """聚焦度柱状图"""
    fig, ax = plt.subplots(figsize=(8, 5))
    names = list(focus_scores.keys())
    vals = [focus_scores[n] * 100 for n in names]
    clrs = [COLORS.get(n, '#888') for n in names]

    bars = ax.bar(names, vals, color=clrs, width=0.6)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f'{v:.1f}%', ha='center', fontsize=11, fontweight='bold')

    ax.set(ylabel='High-activation area ratio (%)', title='Attention Focus Comparison')
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    _save_fig(fig, os.path.join(save_dir, 'focus_comparison.png'))


# ============================================================
#  结果保存
# ============================================================

def save_results_json(results, save_dir):
    """保存结果到 JSON"""
    path = os.path.join(save_dir, 'results.json')
    with open(path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f'  Results JSON saved: {path}')
