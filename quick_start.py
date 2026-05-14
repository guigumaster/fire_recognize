"""
快速开始脚本 - 用于快速测试和演示
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

from model import create_model
from dataset import get_transforms


def create_dummy_data(num_samples=100, batch_size=8, input_size=224):
    """创建虚拟数据用于测试"""
    # 创建随机图像数据
    images = torch.randn(num_samples, 3, input_size, input_size)
    labels = torch.randint(0, 3, (num_samples,))

    dataset = TensorDataset(images, labels)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    return loader


def quick_train(epochs=2):
    """快速训练演示"""
    print("=" * 60)
    print("火灾检测模型 - 快速测试")
    print("=" * 60)

    # 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n使用设备: {device}")

    # 创建模型
    print("\n创建模型...")
    model = create_model("resnet50", num_classes=3, pretrained=False, dropout=0.5)
    model = model.to(device)

    # 统计参数
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")

    # 创建虚拟数据
    print("\n创建虚拟数据...")
    train_loader = create_dummy_data(num_samples=64, batch_size=8)
    val_loader = create_dummy_data(num_samples=32, batch_size=8)

    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # 训练循环
    print(f"\n开始训练 ({epochs} epochs)...")
    print("-" * 60)

    for epoch in range(1, epochs + 1):
        # 训练
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()

        train_acc = 100. * train_correct / train_total
        train_loss = train_loss / len(train_loader)

        # 验证
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        val_acc = 100. * val_correct / val_total
        val_loss = val_loss / len(val_loader)

        print(f"Epoch {epoch}/{epochs}:")
        print(f"  Train - Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%")
        print(f"  Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%")

    print("-" * 60)
    print("训练完成!")

    # 测试预测
    print("\n测试预测...")
    model.eval()
    with torch.no_grad():
        test_image = torch.randn(1, 3, 224, 224).to(device)
        output = model(test_image)
        probabilities = torch.softmax(output, dim=1)
        _, predicted = output.max(1)

        class_names = {
            0: "Feu (火灾)",
            1: "Pas de Feu (无火灾)",
            2: "Début de Feu (火灾初期)"
        }

        print(f"预测类别: {predicted.item()} - {class_names[predicted.item()]}")
        print(f"概率分布:")
        for i, prob in enumerate(probabilities[0]):
            print(f"  {i} - {class_names[i]}: {prob.item():.4f}")

    print("\n" + "=" * 60)
    print("所有测试通过!")
    print("=" * 60)


if __name__ == "__main__":
    quick_train(epochs=2)
