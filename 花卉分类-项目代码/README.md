# 基于注意力机制的花卉图像分类

## 项目简介

本项目基于 Oxford Flowers-102 花卉数据集，设计三阶段渐进式实验，系统研究注意力机制在细粒度图像分类中的作用。

**三阶段实验**：
1. **基线模型对比**：VGG16 / ResNet18 / ResNet34 / ResNet50
2. **注意力消融实验**：在 ResNet-18 上插入 SE / CBAM / ECA 三种注意力模块
3. **Grad-CAM 可视化**：热力图 + 聚焦度量化分析

**核心结果**：
- ResNet50 基线最优：93.19% Top-1 准确率
- ECA 仅增加 36 个参数即提升 +1.27%（90.55% → 91.82%）
- 聚焦度与准确率正相关，ECA 最集中（31.87%）

---

## 环境搭建

### 1. 创建虚拟环境（推荐 Python 3.8~3.11）

```bash
conda create -n flowers python=3.10 -y
conda activate flowers
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

依赖包括：`torch`, `torchvision`, `numpy`, `matplotlib`, `scikit-learn`, `tqdm`

### 3. 预下载数据集（可选）

```bash
python download_data.py
```

数据集约 350MB，通过 torchvision 自动下载到 `data/` 目录。训练时如果没有提前下载，也会自动下载。

---

## 运行训练

**核心入口文件**：`src/train.py`

```bash
# 运行全部三阶段实验（推荐，RTX 4090 约15分钟）
python -m src.train --stage all

# 仅运行基线模型对比
python -m src.train --stage baseline

# 仅运行注意力消融实验
python -m src.train --stage attention

# 自定义参数（如减少 epoch 加速测试）
python -m src.train --stage all --epochs 10 --batch_size 16
```

**训练完成后**，所有结果自动保存到 `results/` 目录：
- 12 张 PNG 图表（训练曲线、指标对比、混淆矩阵、Grad-CAM 热力图等）
- `results.json` 数值结果汇总

---

## AutoDL 云服务器训练（无本地 GPU 时使用）

### 步骤 1：租用服务器

在 [autodl.com](https://www.autodl.com) 注册并租用一台带 GPU 的实例：
- 推荐选择 **RTX 4090**（24GB显存）
- 镜像选择 **PyTorch 2.0+** 版本

### 步骤 2：上传代码

**方法一：通过 JupyterLab**（最简单）
- AutoDL 实例自带 JupyterLab，直接在网页上传文件即可

**方法二：通过 scp 命令**
```bash
# 在本地打包项目（排除不需要的文件）
tar czf project.tar.gz --exclude='data' --exclude='results' --exclude='*.pdf' .

# 上传到服务器（端口和地址在 AutoDL 控制台查看）
scp -P <端口> project.tar.gz root@<服务器地址>:/root/
```

### 步骤 3：SSH 登录服务器

```bash
ssh -p <端口> root@<服务器地址>
# 输入密码（在 AutoDL 控制台查看）
```

### 步骤 4：服务器端操作

```bash
# 解压代码
cd /root && mkdir -p project && cd project
tar xzf ../project.tar.gz

# 安装依赖
pip install -r requirements.txt

# 后台运行训练（关闭 SSH 也不会中断）
nohup python -m src.train --stage all > train.log 2>&1 &

# 查看训练进度
tail -f train.log

# 查看是否还在运行
ps aux | grep train.py
```

### 步骤 5：下载结果

```bash
# 在本地执行，将服务器结果下载到本地
scp -P <端口> -r root@<服务器地址>:/root/project/results/ ./results/
```

### 注意事项

- 数据集首次运行会自动下载（约 350MB），服务器网速通常很快
- `nohup` 命令可以保证 SSH 断开后训练继续运行
- 全部实验在 RTX 4090 上约 15 分钟，纯 CPU 约 2~3 小时
- 训练完成后记得**关闭/释放服务器**，避免持续扣费

---

## 代码架构

```
src/
├── config.py    # 全局配置（超参数、模型列表、颜色方案等）
├── dataset.py   # 数据加载（Flowers-102下载、Transform、DataLoader、CutMix）
├── model.py     # 模型定义（VGG16/ResNet基线、SE/CBAM/ECA注意力模块）
├── train.py     # 训练主控（三阶段实验编排、GradCAM实现、结果保存）
└── utils.py     # 可视化（12种图表绘制函数）
```

### 代码执行流程

1. **初始化**：解析参数 → 设置随机种子(42) → 检测 GPU
2. **数据加载**：torchvision 自动下载 Flowers-102 → 构建 DataLoader
3. **Stage 1 基线对比**：依次训练 VGG16/ResNet18/34/50（各 50 epoch）→ 保存最优权重 → 测试集评估
4. **Stage 2 注意力消融**：ResNet-18 上测试 Baseline/SE/CBAM/ECA → 使用 Warmup+CutMix+Label Smoothing
5. **Stage 3 Grad-CAM**：对 4 个模型生成热力图 → 计算聚焦度
6. **保存结果**：数值写入 `results.json`，图表写入各子目录

---

## 结果文件说明

```
results/
├── 01_data/                  # 数据集样本展示
│   └── flowers102_samples.png
├── 02_baseline/              # 基线模型结果
│   ├── baseline_training_curves.png   # 训练曲线（Loss/Acc）
│   ├── baseline_metrics.png           # 测试指标柱状图
│   ├── params_vs_accuracy.png         # 参数量vs准确率
│   └── confusion_matrix.png           # 混淆矩阵
├── 03_attention/             # 注意力消融结果
│   ├── attention_training_curves.png  # 消融训练曲线
│   ├── attention_metrics.png          # 消融指标对比
│   └── attention_efficiency.png       # 参数效率图
├── 04_gradcam/               # Grad-CAM 可视化
│   ├── gradcam_comparison.png         # 4模型热力图对比
│   ├── gradcam_detail.png             # 单张详细分析
│   └── focus_comparison.png           # 聚焦度柱状图
├── 配图/                     # figure-tools 生成的架构图
│   ├── 项目流程图.png
│   ├── 注意力模块架构图.png
│   ├── GradCAM可视化流程图.png
│   ├── ResNet残差块与注意力模块.png
│   ├── CutMix数据增强示意图.png
│   ├── 训练策略流程图.png
│   └── 代码架构模块图.png
└── results.json              # 所有数值结果汇总
```

---

## 技术栈

| 类别 | 具体技术 |
|------|---------|
| 深度学习框架 | PyTorch 2.0+, torchvision |
| 骨干网络 | VGG16 / ResNet18 / ResNet34 / ResNet50（ImageNet预训练） |
| 注意力模块 | SE / CBAM / ECA（即插即用） |
| 训练技巧 | CosineAnnealingLR, CutMix, Label Smoothing, Warmup |
| 可解释性 | Grad-CAM 热力图 + 聚焦度分析 |
| 硬件 | NVIDIA RTX 4090 24GB（AutoDL云服务器） |
