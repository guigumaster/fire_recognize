"""
火灾监测模型定义
使用预训练的ResNet50作为基础模型
"""

import torch
import torch.nn as nn
from torchvision import models


class FireDetectionModel(nn.Module):
    """
    火灾检测模型
    基于预训练ResNet50，修改最后一层进行三分类
    """

    def __init__(
        self,
        num_classes: int = 3,
        pretrained: bool = True,
        dropout: float = 0.5
    ):
        """
        Args:
            num_classes: 类别数（3类：火灾、无火灾、火灾初期）
            pretrained: 是否使用预训练权重
            dropout: Dropout比率
        """
        super(FireDetectionModel, self).__init__()

        # 加载预训练的ResNet50
        self.backbone = models.resnet50(weights='IMAGENET1K_V2' if pretrained else None)

        # 获取特征维度
        in_features = self.backbone.fc.in_features

        # 替换最后的全连接层
        self.backbone.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def get_backbone_features(self, x: torch.Tensor) -> torch.Tensor:
        """获取骨干网络的特征（用于特征分析）"""
        # 移除最后的全连接层
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)

        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)

        return x


class FireDetectionModelEfficient(nn.Module):
    """
    使用EfficientNet的火灾检测模型（更轻量）
    """

    def __init__(
        self,
        num_classes: int = 3,
        pretrained: bool = True,
        dropout: float = 0.3
    ):
        super(FireDetectionModelEfficient, self).__init__()

        # 加载预训练的EfficientNet-B0
        self.backbone = models.efficientnet_b0(
            weights='IMAGENET1K_V1' if pretrained else None
        )

        # 获取特征维度
        in_features = self.backbone.classifier[1].in_features

        # 替换分类器
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def create_model(
    model_name: str = "resnet50",
    num_classes: int = 3,
    pretrained: bool = True,
    dropout: float = 0.5
) -> nn.Module:
    """
    创建模型工厂函数

    Args:
        model_name: 模型名称 ('resnet50', 'efficientnet')
        num_classes: 类别数
        pretrained: 是否使用预训练权重
        dropout: Dropout比率

    Returns:
        模型实例
    """
    if model_name == "resnet50":
        return FireDetectionModel(num_classes, pretrained, dropout)
    elif model_name == "efficientnet":
        return FireDetectionModelEfficient(num_classes, pretrained, dropout)
    else:
        raise ValueError(f"Unknown model name: {model_name}")


def count_parameters(model: nn.Module) -> int:
    """计算模型参数数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # 测试模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 创建模型
    model = create_model("resnet50", num_classes=3, pretrained=False)
    model = model.to(device)

    # 打印模型信息
    print(f"Model: ResNet50")
    print(f"Trainable parameters: {count_parameters(model):,}")

    # 测试前向传播
    batch_size = 4
    x = torch.randn(batch_size, 3, 224, 224).to(device)
    output = model(x)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output: {output}")

    # 测试EfficientNet
    model_eff = create_model("efficientnet", num_classes=3, pretrained=False)
    model_eff = model_eff.to(device)
    print(f"\nModel: EfficientNet-B0")
    print(f"Trainable parameters: {count_parameters(model_eff):,}")

    output_eff = model_eff(x)
    print(f"Output shape: {output_eff.shape}")
