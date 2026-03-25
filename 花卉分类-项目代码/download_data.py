"""
下载 Flowers-102 数据集
运行: python download_data.py
"""
from torchvision.datasets import Flowers102

DATA_DIR = './data'
print('Downloading Flowers-102 dataset...')
for split in ['train', 'val', 'test']:
    Flowers102(root=DATA_DIR, split=split, download=True)
    print(f'  {split} split ready')
print('Done!')
