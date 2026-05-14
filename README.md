# 火灾监测图像分类

基于PyTorch的火灾监测图像分类项目，用于Kaggle比赛。

## 项目结构

```
fire_recognize/
├── download_data.py      # 数据下载脚本
├── dataset.py            # 数据集处理
├── model.py              # 模型定义
├── train.py              # 训练脚本
├── predict.py            # 预测和提交脚本
├── requirements.txt      # 依赖项
└── README.md             # 项目说明
```

## 类别定义

- **0**: 火灾 (Feu)
- **1**: 无火灾 (Pas de Feu)
- **2**: 火灾初期 (Début de Feu)

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 下载数据

```bash
python download_data.py
```

这将下载以下数据集：
- FIRE_DATABASE_1
- FIRE_DATABASE_2
- FIRE_DATABASE_3
- TestData

### 3. 训练模型

```bash
# 使用ResNet50（推荐）
python train.py --model resnet50 --epochs 50 --batch_size 32

# 使用EfficientNet（更轻量）
python train.py --model efficientnet --epochs 50 --batch_size 64

# 完整参数
python train.py \
    --model resnet50 \
    --epochs 50 \
    --batch_size 32 \
    --lr 1e-4 \
    --weight_decay 1e-4 \
    --dropout 0.5 \
    --scheduler plateau \
    --input_size 224
```

训练结果将保存在 `checkpoints/` 目录下。

### 4. 生成提交文件

```bash
python predict.py \
    --checkpoint checkpoints/resnet50_20240514_123456/best_model.pth \
    --test_dir data/TestData \
    --output submission.csv
```

## 训练参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model` | resnet50 | 模型类型 (resnet50/efficientnet) |
| `--epochs` | 50 | 训练轮数 |
| `--batch_size` | 32 | 批次大小 |
| `--lr` | 1e-4 | 学习率 |
| `--weight_decay` | 1e-4 | 权重衰减 |
| `--dropout` | 0.5 | Dropout比率 |
| `--scheduler` | plateau | 学习率调度器 |
| `--input_size` | 224 | 输入图像大小 |
| `--val_split` | 0.2 | 验证集比例 |

## 模型架构

### ResNet50版本
- 基础网络：ResNet50 (ImageNet预训练)
- 自定义分类头：
  - Dropout(0.5)
  - Linear(2048, 512)
  - ReLU
  - Dropout(0.5)
  - Linear(512, 3)

### EfficientNet版本
- 基础网络：EfficientNet-B0 (ImageNet预训练)
- 自定义分类头：
  - Dropout(0.3)
  - Linear(1280, 3)

## 数据增强

训练时使用的数据增强：
- Resize + RandomCrop
- RandomHorizontalFlip
- RandomRotation (±15°)
- ColorJitter (brightness, contrast, saturation)
- Normalize

## 评估指标

- **Precision**: 主要评估指标
- **Accuracy**: 准确率
- **Recall**: 召回率
- **F1 Score**: F1分数

## 提交格式

生成的 `submission.csv` 格式：

```csv
ImageID,Label
image001,0
image002,1
image003,2
...
```

## 注意事项

1. 确保有足够的磁盘空间下载数据集
2. 训练需要GPU支持以获得最佳性能
3. 可以使用TensorBoard查看训练过程：`tensorboard --logdir checkpoints/*/logs`
4. 建议先运行少量epochs测试代码是否正确

## 单张图像预测

```bash
python predict.py \
    --checkpoint checkpoints/best_model.pth \
    --single_image path/to/image.jpg
```
