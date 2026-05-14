"""
火灾检测模型训练脚本
"""

import os
import json
import time
import argparse
from pathlib import Path
from typing import Dict, Tuple
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
from tqdm import tqdm

from model import create_model, count_parameters
from dataset import get_data_loaders


def set_seed(seed: int = 42):
    """设置随机种子"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def train_epoch(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int
) -> Dict[str, float]:
    """训练一个epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Train]")
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)

        # 前向传播
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        # 反向传播
        loss.backward()
        optimizer.step()

        # 统计
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        # 更新进度条
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100.*correct/total:.2f}%'
        })

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100. * correct / total
    epoch_precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)

    return {
        'loss': epoch_loss,
        'accuracy': epoch_acc,
        'precision': epoch_precision
    }


def validate(
    model: nn.Module,
    val_loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epoch: int
) -> Dict[str, float]:
    """验证"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        pbar = tqdm(val_loader, desc=f"Epoch {epoch} [Val]")
        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })

    epoch_loss = running_loss / len(val_loader)
    epoch_acc = 100. * correct / total
    epoch_precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    epoch_recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    epoch_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)

    # 混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)

    return {
        'loss': epoch_loss,
        'accuracy': epoch_acc,
        'precision': epoch_precision,
        'recall': epoch_recall,
        'f1': epoch_f1,
        'confusion_matrix': cm
    }


def train(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    config: Dict,
    device: torch.device,
    save_dir: Path
):
    """训练主函数"""

    # 创建保存目录
    save_dir.mkdir(parents=True, exist_ok=True)

    # TensorBoard
    writer = SummaryWriter(log_dir=save_dir / 'logs')

    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss(label_smoothing=config.get('label_smoothing', 0.1))
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['lr'],
        weight_decay=config['weight_decay']
    )

    # 学习率调度器
    if config['scheduler'] == 'plateau':
        scheduler = ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=3, verbose=True
        )
    elif config['scheduler'] == 'cosine':
        scheduler = CosineAnnealingLR(
            optimizer, T_max=config['epochs'], eta_min=config['lr'] * 0.01
        )
    else:
        scheduler = None

    # 训练循环
    best_precision = 0.0
    best_epoch = 0
    history = []

    for epoch in range(1, config['epochs'] + 1):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch}/{config['epochs']}")
        print(f"LR: {optimizer.param_groups[0]['lr']:.6f}")
        print(f"{'='*50}")

        # 训练
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device, epoch)

        # 验证
        val_metrics = validate(model, val_loader, criterion, device, epoch)

        # 更新学习率
        if scheduler is not None:
            if config['scheduler'] == 'plateau':
                scheduler.step(val_metrics['precision'])
            else:
                scheduler.step()

        # 记录到TensorBoard
        writer.add_scalar('Loss/train', train_metrics['loss'], epoch)
        writer.add_scalar('Loss/val', val_metrics['loss'], epoch)
        writer.add_scalar('Accuracy/train', train_metrics['accuracy'], epoch)
        writer.add_scalar('Accuracy/val', val_metrics['accuracy'], epoch)
        writer.add_scalar('Precision/train', train_metrics['precision'], epoch)
        writer.add_scalar('Precision/val', val_metrics['precision'], epoch)
        writer.add_scalar('Recall/val', val_metrics['recall'], epoch)
        writer.add_scalar('F1/val', val_metrics['f1'], epoch)

        # 打印结果
        print(f"\nTrain - Loss: {train_metrics['loss']:.4f}, "
              f"Acc: {train_metrics['accuracy']:.2f}%, "
              f"Precision: {train_metrics['precision']:.4f}")
        print(f"Val   - Loss: {val_metrics['loss']:.4f}, "
              f"Acc: {val_metrics['accuracy']:.2f}%, "
              f"Precision: {val_metrics['precision']:.4f}, "
              f"Recall: {val_metrics['recall']:.4f}, "
              f"F1: {val_metrics['f1']:.4f}")
        print(f"Confusion Matrix:\n{val_metrics['confusion_matrix']}")

        # 保存历史
        history.append({
            'epoch': epoch,
            'train': train_metrics,
            'val': val_metrics
        })

        # 保存最佳模型
        if val_metrics['precision'] > best_precision:
            best_precision = val_metrics['precision']
            best_epoch = epoch
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'precision': best_precision,
                'config': config
            }, save_dir / 'best_model.pth')
            print(f"✓ Saved best model (precision: {best_precision:.4f})")

        # 保存最新模型
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'config': config
        }, save_dir / 'last_model.pth')

    writer.close()

    # 保存训练历史
    with open(save_dir / 'history.json', 'w') as f:
        json.dump(history, f, indent=2)

    print(f"\n{'='*50}")
    print(f"Training completed!")
    print(f"Best precision: {best_precision:.4f} (epoch {best_epoch})")
    print(f"{'='*50}")


def main():
    parser = argparse.ArgumentParser(description='Train Fire Detection Model')
    parser.add_argument('--data_dirs', nargs='+', default=['data/FIRE_DATABASE_1', 'data/FIRE_DATABASE_2', 'data/FIRE_DATABASE_3'],
                        help='数据目录列表')
    parser.add_argument('--model', type=str, default='resnet50', choices=['resnet50', 'efficientnet'],
                        help='模型类型')
    parser.add_argument('--epochs', type=int, default=50, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=32, help='批次大小')
    parser.add_argument('--lr', type=float, default=1e-4, help='学习率')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='权重衰减')
    parser.add_argument('--dropout', type=float, default=0.5, help='Dropout比率')
    parser.add_argument('--scheduler', type=str, default='plateau', choices=['plateau', 'cosine', 'none'],
                        help='学习率调度器')
    parser.add_argument('--label_smoothing', type=float, default=0.1, help='标签平滑')
    parser.add_argument('--input_size', type=int, default=224, help='输入图像大小')
    parser.add_argument('--val_split', type=float, default=0.2, help='验证集比例')
    parser.add_argument('--num_workers', type=int, default=4, help='数据加载线程数')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--save_dir', type=str, default='checkpoints', help='保存目录')
    parser.add_argument('--device', type=str, default='cuda', help='设备')

    args = parser.parse_args()

    # 设置随机种子
    set_seed(args.seed)

    # 设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 配置
    config = {
        'model': args.model,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'lr': args.lr,
        'weight_decay': args.weight_decay,
        'dropout': args.dropout,
        'scheduler': args.scheduler,
        'label_smoothing': args.label_smoothing,
        'input_size': args.input_size,
        'val_split': args.val_split,
        'seed': args.seed
    }

    print("Configuration:")
    for k, v in config.items():
        print(f"  {k}: {v}")

    # 数据加载器
    print("\nLoading data...")
    train_loader, val_loader = get_data_loaders(
        data_dirs=args.data_dirs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        input_size=args.input_size,
        val_split=args.val_split
    )

    # 创建模型
    print("\nCreating model...")
    model = create_model(
        model_name=args.model,
        num_classes=3,
        pretrained=True,
        dropout=args.dropout
    )
    model = model.to(device)
    print(f"Model: {args.model}")
    print(f"Trainable parameters: {count_parameters(model):,}")

    # 保存目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = Path(args.save_dir) / f"{args.model}_{timestamp}"

    # 训练
    print("\nStarting training...")
    train(model, train_loader, val_loader, config, device, save_dir)


if __name__ == "__main__":
    main()
