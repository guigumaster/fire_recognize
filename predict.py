"""
火灾检测模型预测和提交脚本
生成Kaggle提交格式的CSV文件
"""

import os
import argparse
import csv
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
from tqdm import tqdm

from model import create_model
from dataset import get_test_loader


def load_model(checkpoint_path: str, device: torch.device) -> nn.Module:
    """加载训练好的模型"""
    print(f"Loading model from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    config = checkpoint.get('config', {})
    model_name = config.get('model', 'resnet50')
    dropout = config.get('dropout', 0.5)

    model = create_model(
        model_name=model_name,
        num_classes=3,
        pretrained=False,
        dropout=dropout
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    print(f"Loaded model (epoch {checkpoint.get('epoch', 'unknown')})")
    print(f"Model type: {model_name}")

    return model


def predict(
    model: nn.Module,
    test_loader: torch.utils.data.DataLoader,
    device: torch.device
) -> List[Tuple[str, int]]:
    """
    对测试集进行预测

    Returns:
        List of (image_id, predicted_label) tuples
    """
    results = []

    with torch.no_grad():
        for images, image_ids in tqdm(test_loader, desc="Predicting"):
            images = images.to(device)

            # 前向传播
            outputs = model(images)
            _, predicted = outputs.max(1)

            # 收集结果
            for img_id, pred in zip(image_ids, predicted.cpu().numpy()):
                results.append((img_id, int(pred)))

    return results


def save_submission(
    results: List[Tuple[str, int]],
    output_path: str,
    class_names: dict = None
):
    """
    保存提交文件

    Args:
        results: List of (image_id, label) tuples
        output_path: 输出CSV路径
        class_names: 类别名称映射 {label: name}
    """
    if class_names is None:
        class_names = {
            0: "Feu",
            1: "Pas de Feu",
            2: "Début de Feu"
        }

    # 按ImageID排序
    results = sorted(results, key=lambda x: x[0])

    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        # 写入表头
        writer.writerow(['ImageID', 'Label'])

        # 写入数据
        for image_id, label in results:
            writer.writerow([image_id, label])

    print(f"\nSubmission saved to: {output_path}")
    print(f"Total predictions: {len(results)}")

    # 统计各类别数量
    label_counts = {}
    for _, label in results:
        label_counts[label] = label_counts.get(label, 0) + 1

    print("\nPrediction distribution:")
    for label, count in sorted(label_counts.items()):
        name = class_names.get(label, f"Class {label}")
        percentage = 100.0 * count / len(results)
        print(f"  {label} ({name}): {count} ({percentage:.2f}%)")


def predict_single_image(
    model: nn.Module,
    image_path: str,
    device: torch.device,
    input_size: int = 224
):
    """对单张图像进行预测"""
    from PIL import Image
    from torchvision import transforms

    # 预处理
    transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.CenterCrop((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])

    # 加载图像
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)

    # 预测
    with torch.no_grad():
        output = model(image_tensor)
        probabilities = torch.softmax(output, dim=1)
        _, predicted = output.max(1)

    class_names = {
        0: "Feu (火灾)",
        1: "Pas de Feu (无火灾)",
        2: "Début de Feu (火灾初期)"
    }

    pred_label = predicted.item()
    probs = probabilities[0].cpu().numpy()

    print(f"\nPrediction for {image_path}:")
    print(f"  Predicted class: {pred_label} - {class_names[pred_label]}")
    print(f"  Probabilities:")
    for i, prob in enumerate(probs):
        print(f"    {i} - {class_names[i]}: {prob:.4f}")

    return pred_label, probs


def main():
    parser = argparse.ArgumentParser(description='Predict Fire Detection')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='模型检查点路径')
    parser.add_argument('--test_dir', type=str, default='data/TestData',
                        help='测试数据目录')
    parser.add_argument('--output', type=str, default='submission.csv',
                        help='输出CSV文件路径')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='批次大小')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='数据加载线程数')
    parser.add_argument('--input_size', type=int, default=224,
                        help='输入图像大小')
    parser.add_argument('--device', type=str, default='cuda',
                        help='设备')
    parser.add_argument('--single_image', type=str, default=None,
                        help='单张图像预测路径（可选）')

    args = parser.parse_args()

    # 设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 加载模型
    model = load_model(args.checkpoint, device)

    # 单张图像预测
    if args.single_image:
        predict_single_image(model, args.single_image, device, args.input_size)
        return

    # 批量预测
    print(f"\nLoading test data from {args.test_dir}...")
    test_loader = get_test_loader(
        test_dir=args.test_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        input_size=args.input_size
    )

    print(f"\nPredicting...")
    results = predict(model, test_loader, device)

    # 保存结果
    save_submission(results, args.output)

    print("\nDone!")


if __name__ == "__main__":
    main()
