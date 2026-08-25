#!/usr/bin/env python3
"""Train the frozen-backbone ResNet-18 CIFAR-10 baseline."""

import argparse

# === RTX 5060 Blackwell 优化 ===
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
try:
    from gpu_optimize import setup_rtx5060_optimizations, create_optimized_dataloader, BlackwellAMPTrainer
    setup_rtx5060_optimizations()
except ImportError:
    pass
# === 优化结束 ===
import json
from pathlib import Path

import yaml

from shift_cp.datasets import cifar_loaders
from shift_cp.model import build_resnet18
from shift_cp.runtime import require_torch, seed_everything, select_device


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--data-root", default="C:/Users/PC/Documents/Codex/实验/06_主线项目/021_保序预测与分布偏移风险控制/04_数据与划分")
    parser.add_argument("--output-dir", default="C:/Users/PC/Documents/Codex/实验/06_主线项目/021_保序预测与分布偏移风险控制/05_运行记录/本地运行_2026-08-22")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dataset", choices=("CIFAR10", "CIFAR100"), default="CIFAR10")
    return parser.parse_args()


def run_epoch(torch, model, loader, optimizer, criterion, device, training):
    model.train(training)
    total_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return {"loss": total_loss / total, "accuracy": correct / total, "n": total}


def main():
    args = parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    torch = require_torch()
    seed_everything(args.seed, torch)
    device = select_device(torch, args.device)
    max_samples = args.max_samples if args.max_samples else (256 if args.smoke else None)
    epochs = 1 if args.smoke else args.epochs
    loaders = cifar_loaders(
        args.data_root, args.seed, args.dataset, args.batch_size, args.num_workers, max_samples,
        synthetic=args.synthetic or args.smoke,
    )
    model_config = config["model"]
    model = build_resnet18(
        num_classes=100 if args.dataset == "CIFAR100" else 10,
        pretrained=(model_config.get("pretrained") == "imagenet" and not args.smoke),
        freeze_backbone=model_config.get("freeze_backbone", False),
    ).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    learning_rate = args.lr if args.lr is not None else config.get("training", {}).get("lr", 1e-3)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad], lr=learning_rate
    )
    history = []
    for epoch in range(epochs):
        train_metrics = run_epoch(torch, model, loaders["train"], optimizer, criterion, device, True)
        validation_metrics = run_epoch(torch, model, loaders["validation"], optimizer, criterion, device, False)
        row = {"epoch": epoch + 1, "train": train_metrics, "validation": validation_metrics}
        history.append(row)
        print(json.dumps(row, ensure_ascii=False))

    output_dir = Path(args.output_dir) / args.run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "seed": args.seed, "config": config}, output_dir / "model.pt")
    (output_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "trained", "run_dir": str(output_dir), "device": str(device)}))


if __name__ == "__main__":
    main()

