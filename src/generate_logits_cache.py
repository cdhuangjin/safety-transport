#!/usr/bin/env python3
"""生成ImageNet-R的logits-cache文件，用于021跨域实验"""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, datasets
from torchvision.models import resnet18, ResNet18_Weights
from torch.utils.data import DataLoader


def extract_features_and_logits(model: nn.Module, loader: DataLoader, device: torch.device):
    """提取特征和logits"""
    model.eval()
    all_logits = []
    all_labels = []
    all_features = []
    
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            # 获取logits
            logits = model(images)
            all_logits.append(logits.cpu().numpy())
            all_labels.append(labels.numpy())
    
    return np.concatenate(all_logits, axis=0), np.concatenate(all_labels, axis=0)


def main():
    parser = argparse.ArgumentParser(description="生成logits-cache文件")
    parser.add_argument("--dataset", choices=["imagenet100", "mini-imagenet", "cifar10c"], required=True)
    parser.add_argument("--data-root", required=True, help="数据集根目录")
    parser.add_argument("--output", required=True, help="输出.npz文件路径")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=None, help="最大样本数（用于调试）")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    
    args = parser.parse_args()
    
    # 设置设备
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    
    print(f"使用设备: {device}")
    
    # 加载预训练模型
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(512, 1000)  # ImageNet有1000类
    model = model.to(device)
    model.eval()
    
    # 数据预处理
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 加载数据集
    if args.dataset == "imagenet100":
        # ImageNet100数据集
        data_path = Path(args.data_root) / "imagenet100"
        if not data_path.exists():
            print(f"错误: ImageNet100数据集不存在: {data_path}")
            return
        
        dataset = datasets.ImageFolder(data_path, transform=transform)
        print(f"ImageNet100数据集大小: {len(dataset)}")
    
    elif args.dataset == "mini-imagenet":
        # mini-imagenet数据集
        data_path = Path(args.data_root) / "mini-imagenet"
        if not data_path.exists():
            print(f"错误: mini-imagenet数据集不存在: {data_path}")
            return
        
        dataset = datasets.ImageFolder(data_path, transform=transform)
        print(f"mini-imagenet数据集大小: {len(dataset)}")
    
    elif args.dataset == "cifar10c":
        # CIFAR-10-C数据集
        data_path = Path(args.data_root) / "extracted" / "CIFAR-10-C"
        if not data_path.exists():
            print(f"错误: CIFAR-10-C数据集不存在: {data_path}")
            return
        
        # CIFAR-10-C需要特殊处理
        # 这里简化处理，实际需要根据具体格式调整
        print("CIFAR-10-C需要特殊处理，请使用专门的评估脚本")
        return
    
    # 限制样本数
    if args.max_samples and args.max_samples < len(dataset):
        indices = np.random.choice(len(dataset), args.max_samples, replace=False)
        dataset = torch.utils.data.Subset(dataset, indices)
        print(f"限制样本数: {args.max_samples}")
    
    # 创建数据加载器
    loader = DataLoader(
        dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    # 提取特征和logits
    print("开始提取logits...")
    logits, labels = extract_features_and_logits(model, loader, device)
    
    # 保存结果
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    np.savez(output_path, logits=logits, labels=labels)
    
    print(f"logits-cache已保存: {output_path}")
    print(f"logits形状: {logits.shape}")
    print(f"labels形状: {labels.shape}")
    print(f"类别数: {len(np.unique(labels))}")


if __name__ == "__main__":
    main()
