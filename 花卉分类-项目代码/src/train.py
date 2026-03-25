"""
训练与评估脚本
支持：基线模型对比、注意力消融实验、GradCAM可视化
"""
import os
import sys
import copy
import time
import json
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from tqdm import tqdm
from sklearn.metrics import f1_score, confusion_matrix

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import DEFAULT_CONFIG, BASELINE_MODELS, ATTENTION_CONFIG, GRADCAM_CONFIG, DATASET
from src.dataset import load_datasets, get_dataloaders, cutmix_data, get_raw_dataset
from src.model import (
    build_baseline_model, build_resnet18_with_attention, count_params,
)
from src.utils import (
    plot_baseline_training_curves, plot_baseline_metrics_bar,
    plot_params_vs_accuracy, plot_confusion_matrix_heatmap,
    plot_attention_training_curves, plot_attention_metrics_bar,
    plot_attention_efficiency, plot_sample_images,
    plot_gradcam_comparison, plot_gradcam_detail, plot_focus_bar,
    save_results_json,
)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
#  训练 / 评估
# ============================================================

def train_one_epoch(model, loader, criterion, optimizer, device, cutmix_alpha=0.0):
    """训练一个 epoch"""
    model.train()
    total_loss, correct, total = 0, 0, 0

    for imgs, labels in tqdm(loader, desc='  Train', leave=False):
        imgs, labels = imgs.to(device), labels.to(device)

        if cutmix_alpha > 0 and random.random() < 0.5:
            imgs, y_a, y_b, lam = cutmix_data(imgs, labels, cutmix_alpha)
            optimizer.zero_grad()
            out = model(imgs)
            loss = lam * criterion(out, y_a) + (1 - lam) * criterion(out, y_b)
        else:
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=DEFAULT_CONFIG['grad_clip'])
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        correct += (out.argmax(1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, device):
    """评估模型，返回 acc, f1, preds, labels"""
    model.eval()
    correct, total = 0, 0
    all_preds, all_labels = [], []

    for imgs, labels in tqdm(loader, desc='  Eval', leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        pred = model(imgs).argmax(1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
        all_preds.extend(pred.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    acc = correct / total
    f1 = f1_score(all_labels, all_preds, average='macro')
    return acc, f1, all_preds, all_labels


# ============================================================
#  Stage 1: 基线模型对比
# ============================================================

def run_baseline_experiment(device, train_loader, val_loader, test_loader, save_dir):
    """运行基线模型对比实验"""
    print('\n' + '=' * 70)
    print(' Stage 1: Baseline Model Comparison')
    print('=' * 70)

    cfg = DEFAULT_CONFIG
    all_results = {}

    for display_name, model_key in BASELINE_MODELS.items():
        print(f'\n--- Training {display_name} ---')
        set_seed(cfg['seed'])
        model = build_baseline_model(model_key, device)
        params = count_params(model)
        print(f'  Params: {params:,}')

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=cfg['lr'],
                              momentum=cfg['momentum'], weight_decay=cfg['weight_decay'])
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg['epochs'], eta_min=cfg['eta_min'])

        train_losses, train_accs, val_accs = [], [], []
        best_val_acc = 0
        best_state = None
        start_time = time.time()

        for epoch in range(1, cfg['epochs'] + 1):
            loss, t_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
            v_acc, v_f1, _, _ = evaluate(model, val_loader, device)
            scheduler.step()

            train_losses.append(loss)
            train_accs.append(t_acc)
            val_accs.append(v_acc)

            if v_acc > best_val_acc:
                best_val_acc = v_acc
                best_state = copy.deepcopy(model.state_dict())

            if epoch % 10 == 0 or epoch == 1:
                lr_now = optimizer.param_groups[0]['lr']
                print(f'  Epoch {epoch:3d}/{cfg["epochs"]} | Loss: {loss:.4f} | '
                      f'Train: {t_acc*100:.2f}% | Val: {v_acc*100:.2f}% | LR: {lr_now:.6f}')

        elapsed = time.time() - start_time

        model.load_state_dict(best_state)
        test_acc, test_f1, test_preds, test_labels = evaluate(model, test_loader, device)

        print(f'  Done! {elapsed:.0f}s | Best Val: {best_val_acc*100:.2f}% | '
              f'Test Acc: {test_acc*100:.2f}% | Test F1: {test_f1:.4f}')

        all_results[display_name] = {
            'model_key': model_key,
            'params': params,
            'train_losses': train_losses,
            'train_accs': train_accs,
            'val_accs': val_accs,
            'best_val_acc': best_val_acc,
            'test_acc': test_acc,
            'test_f1': test_f1,
            'test_preds': [int(x) for x in test_preds],
            'test_labels': [int(x) for x in test_labels],
            'elapsed': elapsed,
        }

        del model, best_state
        torch.cuda.empty_cache()

    # 生成图表
    sub = os.path.join(save_dir, '02_baseline')
    os.makedirs(sub, exist_ok=True)
    plot_baseline_training_curves(all_results, cfg['epochs'], sub)
    plot_baseline_metrics_bar(all_results, sub)
    plot_params_vs_accuracy(all_results, sub)
    plot_confusion_matrix_heatmap(all_results, sub)

    return all_results


# ============================================================
#  Stage 2: 注意力消融实验
# ============================================================

def run_attention_experiment(device, train_loader, val_loader, test_loader, save_dir):
    """运行注意力消融实验"""
    print('\n' + '=' * 70)
    print(' Stage 2: Attention Module Ablation')
    print('=' * 70)

    cfg = DEFAULT_CONFIG
    attn_cfg = ATTENTION_CONFIG
    all_results = {}

    for attn_name in attn_cfg['modules']:
        print(f'\n--- Training ResNet-18 + {attn_name} ---')
        set_seed(cfg['seed'])
        model = build_resnet18_with_attention(attn_name, device)
        params = count_params(model)
        print(f'  Params: {params:,}')

        criterion = nn.CrossEntropyLoss(label_smoothing=attn_cfg['label_smoothing'])
        optimizer = optim.SGD(model.parameters(), lr=cfg['lr'],
                              momentum=cfg['momentum'], weight_decay=cfg['weight_decay'])
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg['epochs'] - attn_cfg['warmup_epochs'], eta_min=cfg['eta_min'])

        train_losses, val_accs = [], []
        best_val_acc = 0
        best_state = None
        start_time = time.time()

        for epoch in range(1, cfg['epochs'] + 1):
            # Warmup
            if epoch <= attn_cfg['warmup_epochs']:
                warmup_lr = attn_cfg['warmup_start_lr'] + \
                    (cfg['lr'] - attn_cfg['warmup_start_lr']) * (epoch / attn_cfg['warmup_epochs'])
                for pg in optimizer.param_groups:
                    pg['lr'] = warmup_lr

            loss, _ = train_one_epoch(model, train_loader, criterion, optimizer, device,
                                      cutmix_alpha=attn_cfg['cutmix_alpha'])
            v_acc, v_f1, _, _ = evaluate(model, val_loader, device)

            if epoch > attn_cfg['warmup_epochs']:
                scheduler.step()

            train_losses.append(loss)
            val_accs.append(v_acc)

            if v_acc > best_val_acc:
                best_val_acc = v_acc
                best_state = copy.deepcopy(model.state_dict())

            if epoch % 10 == 0 or epoch == 1:
                lr_now = optimizer.param_groups[0]['lr']
                print(f'  Epoch {epoch:3d}/{cfg["epochs"]} | Loss: {loss:.4f} | '
                      f'Val: {v_acc*100:.2f}% | F1: {v_f1:.4f} | LR: {lr_now:.6f}')

        elapsed = time.time() - start_time

        model.load_state_dict(best_state)
        test_acc, test_f1, _, _ = evaluate(model, test_loader, device)

        print(f'  Done! {elapsed:.0f}s | Best Val: {best_val_acc*100:.2f}% | '
              f'Test Acc: {test_acc*100:.2f}% | Test F1: {test_f1:.4f}')

        all_results[attn_name] = {
            'params': params,
            'train_losses': train_losses,
            'val_accs': val_accs,
            'best_val_acc': best_val_acc,
            'test_acc': test_acc,
            'test_f1': test_f1,
            'elapsed': elapsed,
            'model': model,
        }

        del best_state
        torch.cuda.empty_cache()

    # 生成图表
    sub = os.path.join(save_dir, '03_attention')
    os.makedirs(sub, exist_ok=True)
    plot_attention_training_curves(all_results, cfg['epochs'], sub)
    plot_attention_metrics_bar(all_results, sub)
    plot_attention_efficiency(all_results, sub)

    return all_results


# ============================================================
#  Stage 3: GradCAM 可视化
# ============================================================

class GradCAM:
    """Grad-CAM 实现（兼容 ResNet 残差连接）"""
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None
        self._handles = []
        self._handles.append(target_layer.register_forward_hook(self._fwd_hook))
        self._handles.append(target_layer.register_backward_hook(self._bwd_hook))

    def _fwd_hook(self, module, inp, out):
        self.activations = out.clone().detach()

    def _bwd_hook(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].clone().detach()

    def generate(self, x, target_class=None):
        self.model.eval()
        out = self.model(x)
        if target_class is None:
            target_class = out.argmax(1).item()
        self.model.zero_grad()
        one_hot = torch.zeros_like(out)
        one_hot[0, target_class] = 1
        out.backward(gradient=one_hot)

        weights = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam = F.relu((weights * self.activations).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode='bilinear', align_corners=False)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.squeeze().cpu().numpy(), target_class

    def remove_hooks(self):
        for h in self._handles:
            h.remove()


def run_gradcam_experiment(device, attn_results, save_dir, data_dir=None):
    """运行 GradCAM 可视化实验"""
    print('\n' + '=' * 70)
    print(' Stage 3: Grad-CAM Visualization')
    print('=' * 70)

    gcfg = GRADCAM_CONFIG

    # 准备测试图片
    import torchvision.transforms as T
    tf = T.Compose([
        T.Resize(256), T.CenterCrop(224), T.ToTensor(),
        T.Normalize(DATASET['mean'], DATASET['std']),
    ])
    raw_test = get_raw_dataset(data_dir)

    test_imgs, test_labels, raw_imgs = [], [], []
    for idx in gcfg['sample_indices']:
        img, label = raw_test[idx]
        raw_imgs.append(np.array(img.resize((224, 224))))
        test_imgs.append(tf(img).unsqueeze(0).to(device))
        test_labels.append(label)

    print(f'  {len(test_imgs)} test images ready')

    # 提取模型
    loaded_models = {}
    for name, r in attn_results.items():
        if 'model' in r:
            loaded_models[name] = r['model']
            loaded_models[name].eval()

    if not loaded_models:
        print('  No models available for GradCAM. Skipping.')
        return {}

    # GradCAM 对比
    sub = os.path.join(save_dir, '04_gradcam')
    os.makedirs(sub, exist_ok=True)

    all_cams = {}
    for mn, model in loaded_models.items():
        cams = []
        for i in range(len(test_imgs)):
            gc = GradCAM(model, model.layer4[-1].bn2)
            cam, pred = gc.generate(test_imgs[i])
            gc.remove_hooks()
            cams.append((cam, pred))
        all_cams[mn] = cams
        print(f'  {mn}: {len(cams)} GradCAM maps generated')

    plot_gradcam_comparison(raw_imgs, test_labels, loaded_models, all_cams, sub)
    plot_gradcam_detail(raw_imgs, test_labels, loaded_models, all_cams, sub, idx=0)

    # 聚焦度分析
    threshold = gcfg['focus_threshold']
    focus_scores = {}
    for mn in loaded_models:
        scores = [(all_cams[mn][i][0] > threshold).sum() / all_cams[mn][i][0].size
                  for i in range(len(test_imgs))]
        avg = float(np.mean(scores))
        focus_scores[mn] = avg
        tag = 'Focused' if avg < 0.3 else 'Dispersed'
        print(f'  {mn:<12} avg focus: {avg:.2%}  ({tag})')

    plot_focus_bar(focus_scores, sub)

    return focus_scores


# ============================================================
#  Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='Flowers-102 Attention Classification')
    parser.add_argument('--stage', type=str, default='all',
                        choices=['all', 'baseline', 'attention', 'gradcam'],
                        help='Which stage to run')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--data_dir', type=str, default=None)
    parser.add_argument('--save_dir', type=str, default=None)
    args = parser.parse_args()

    # Override config
    if args.epochs:
        DEFAULT_CONFIG['epochs'] = args.epochs
    if args.batch_size:
        DEFAULT_CONFIG['batch_size'] = args.batch_size
    if args.data_dir:
        DEFAULT_CONFIG['data_dir'] = args.data_dir
    save_dir = args.save_dir or DEFAULT_CONFIG['save_dir']
    os.makedirs(save_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    if torch.cuda.is_available():
        print(f'GPU: {torch.cuda.get_device_name(0)}')

    set_seed(DEFAULT_CONFIG['seed'])

    # 加载数据
    train_ds, val_ds, test_ds = load_datasets(DEFAULT_CONFIG['data_dir'])
    train_loader, val_loader, test_loader = get_dataloaders(train_ds, val_ds, test_ds)

    # 样本展示图
    sub_eda = os.path.join(save_dir, '01_data')
    os.makedirs(sub_eda, exist_ok=True)
    plot_sample_images(DEFAULT_CONFIG['data_dir'], sub_eda)

    # Stage 1
    baseline_results = {}
    if args.stage in ['all', 'baseline']:
        baseline_results = run_baseline_experiment(device, train_loader, val_loader, test_loader, save_dir)

    # Stage 2
    attn_results = {}
    if args.stage in ['all', 'attention']:
        attn_results = run_attention_experiment(device, train_loader, val_loader, test_loader, save_dir)

    # Stage 3
    focus_scores = {}
    if args.stage in ['all', 'gradcam']:
        if not attn_results:
            print('\nSkipping GradCAM: no attention models available (run attention stage first)')
        else:
            focus_scores = run_gradcam_experiment(device, attn_results, save_dir, DEFAULT_CONFIG['data_dir'])

    # 保存结果 JSON
    results = {}
    if baseline_results:
        results['baseline'] = {
            k: {kk: vv for kk, vv in v.items() if kk not in ['test_preds', 'test_labels']}
            for k, v in baseline_results.items()
        }
    if attn_results:
        results['attention'] = {
            k: {kk: vv for kk, vv in v.items() if kk not in ['model']}
            for k, v in attn_results.items()
        }
    if focus_scores:
        results['gradcam_focus'] = focus_scores

    save_results_json(results, save_dir)

    print('\n' + '=' * 70)
    print(' ALL DONE')
    print(f' Results saved to: {save_dir}')
    print('=' * 70)


if __name__ == '__main__':
    main()
