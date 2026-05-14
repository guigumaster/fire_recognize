"""
火灾监测数据集处理
"""

import os
import random
from pathlib import Path
from typing import Tuple, List, Optional
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class FireDataset(Dataset):
    """
    火灾监测数据集
    类别:
    - 0: 火灾 (Feu)
    - 1: 无火灾 (Pas de Feu)
    - 2: 火灾初期 (Début de Feu)
    """

    # 类别映射
    CLASS_NAMES = {
        0: "Feu",
        1: "Pas de Feu",
        2: "Début de Feu"
    }

    def __init__(
        self,
        data_dirs: List[str],
        transform: Optional[transforms.Compose] = None,
        train: bool = True,
        val_split: float = 0.2,
        seed: int = 42
    ):
        """
        Args:
            data_dirs: 数据目录列表，支持多个数据库合并
            transform: 图像变换
            train: 是否为训练集
            val_split: 验证集比例
            seed: 随机种子
        """
        self.data_dirs = [Path(d) for d in data_dirs]
        self.transform = transform
        self.train = train
        self.samples = []  # (image_path, label)

        # 收集所有样本
        self._collect_samples()

        # 划分训练/验证集
        random.seed(seed)
        random.shuffle(self.samples)
        split_idx = int(len(self.samples) * (1 - val_split))

        if train:
            self.samples = self.samples[:split_idx]
        else:
            self.samples = self.samples[split_idx:]

        print(f"{'Train' if train else 'Val'} dataset: {len(self.samples)} samples")

    def _collect_samples(self):
        """收集所有样本路径和标签"""
        for data_dir in self.data_dirs:
            if not data_dir.exists():
                print(f"Warning: {data_dir} does not exist, skipping...")
                continue

            # 遍历所有子目录
            for class_dir in data_dir.iterdir():
                if not class_dir.is_dir():
                    continue

                # 根据目录名判断类别
                class_name = class_dir.name.lower()
                if "feu" in class_name and "debut" not in class_name and "début" not in class_name:
                    label = 0  # 火灾
                elif "pas" in class_name or "nofire" in class_name or "non" in class_name:
                    label = 1  # 无火灾
                elif "debut" in class_name or "début" in class_name or "start" in class_name:
                    label = 2  # 火灾初期
                else:
                    print(f"Warning: Unknown class directory {class_name}, skipping...")
                    continue

                # 收集该类别下的所有图像
                for img_path in class_dir.glob("*"):
                    if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp', '.gif']:
                        self.samples.append((str(img_path), label))

        print(f"Total collected samples: {len(self.samples)}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]

        # 加载图像
        image = Image.open(img_path).convert('RGB')

        # 应用变换
        if self.transform:
            image = self.transform(image)

        return image, label


class TestDataset(Dataset):
    """测试数据集"""

    def __init__(self, test_dir: str, transform: Optional[transforms.Compose] = None):
        self.test_dir = Path(test_dir)
        self.transform = transform
        self.image_paths = []

        # 收集所有测试图像
        for img_path in self.test_dir.glob("*"):
            if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp', '.gif']:
                self.image_paths.append(img_path)

        # 按文件名排序
        self.image_paths.sort()
        print(f"Test dataset: {len(self.image_paths)} images")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str]:
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, img_path.stem  # 返回图像和ID（文件名不含扩展名）


def get_transforms(train: bool = True, input_size: int = 224) -> transforms.Compose:
    """
    获取数据变换

    Args:
        train: 是否为训练模式
        input_size: 输入图像大小
    """
    if train:
        return transforms.Compose([
            transforms.Resize((input_size + 32, input_size + 32)),
            transforms.RandomCrop((input_size, input_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((input_size, input_size)),
            transforms.CenterCrop((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])


def get_data_loaders(
    data_dirs: List[str],
    batch_size: int = 32,
    num_workers: int = 4,
    input_size: int = 224,
    val_split: float = 0.2
) -> Tuple[DataLoader, DataLoader]:
    """
    获取训练和验证数据加载器

    Args:
        data_dirs: 数据目录列表
        batch_size: 批次大小
        num_workers: 数据加载线程数
        input_size: 输入图像大小
        val_split: 验证集比例

    Returns:
        train_loader, val_loader
    """
    train_transform = get_transforms(train=True, input_size=input_size)
    val_transform = get_transforms(train=False, input_size=input_size)

    train_dataset = FireDataset(
        data_dirs=data_dirs,
        transform=train_transform,
        train=True,
        val_split=val_split
    )

    val_dataset = FireDataset(
        data_dirs=data_dirs,
        transform=val_transform,
        train=False,
        val_split=val_split
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader


def get_test_loader(
    test_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    input_size: int = 224
) -> DataLoader:
    """
    获取测试数据加载器

    Args:
        test_dir: 测试数据目录
        batch_size: 批次大小
        num_workers: 数据加载线程数
        input_size: 输入图像大小

    Returns:
        test_loader
    """
    test_transform = get_transforms(train=False, input_size=input_size)
    test_dataset = TestDataset(test_dir, transform=test_transform)

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return test_loader


if __name__ == "__main__":
    # 测试数据集
    data_dirs = [
        "data/FIRE_DATABASE_1",
        "data/FIRE_DATABASE_2",
        "data/FIRE_DATABASE_3",
    ]

    # 检查是否存在
    existing_dirs = [d for d in data_dirs if Path(d).exists()]
    if existing_dirs:
        train_loader, val_loader = get_data_loaders(existing_dirs, batch_size=4)

        # 测试加载
        for images, labels in train_loader:
            print(f"Batch shape: {images.shape}")
            print(f"Labels: {labels}")
            break
    else:
        print("No data directories found. Please run download_data.py first.")
