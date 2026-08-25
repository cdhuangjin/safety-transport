import argparse, json, math, statistics
from pathlib import Path
import yaml
import torch
from torch.utils.data import DataLoader
from shift_cp.datasets import cifar10_loaders
from shift_cp.cifar10c import CIFAR10CDataset
from shift_cp.model import build_resnet18
from shift_cp.runtime import seed_everything, select_device
from shift_cp.methods import calibrate_split_aps, calibrate_mondrian_aps, prediction_set, shifted_threshold
from shift_cp.adaptive_aps import calibrate_adaptive_aps


CORRUPTIONS = [
    'gaussian_noise','shot_noise','impulse_noise','defocus_blur','glass_blur','motion_blur','zoom_blur',
    'snow','frost','fog','brightness','contrast','elastic_transform','pixelate','jpeg_compression',
    'speckle_noise','spatter','saturate','gaussian_blur',
]


def collect(model, loader, device):
    probs, labels = [], []
    model.eval()
    with torch.inference_mode():
        for x, y in loader:
            p = torch.softmax(model(x.to(device, non_blocking=True)), dim=1).cpu().tolist()
            probs.extend(p)
            labels.extend(y.tolist())
    return probs, labels


def evaluate(probs, labels, thresholds_by_method, num_classes):
    out = {}
    for name, spec in thresholds_by_method.items():
        sets = []
        for p in probs:
            if name == 'baseline':
                s = prediction_set(p, spec['t'])
            elif name == 'tail':
                s = prediction_set(p, spec['ts'])
            elif name == 'calibration_guard':
                t, _ = shifted_threshold(spec['t'], spec['cal_probs'], [p], gain=spec['gain'])
                s = prediction_set(p, t)
            elif name == 'full':
                base_s = prediction_set(p, spec['ts'])
                t, drift = shifted_threshold(spec['t'], spec['cal_probs'], [p], gain=spec['gain'])
                s = base_s
                if len(s) == 0 and drift > 0.5:
                    s = [int(max(range(len(p)), key=lambda c: p[c]))]
            else:
                raise ValueError(name)
            sets.append(s)
        covered = [int(y in s) for s, y in zip(sets, labels)]
        sizes = [len(s) for s in sets]
        class_coverage = {c: {'covered': 0, 'total': 0} for c in range(num_classes)}
        for y, s in zip(labels, sets):
            class_coverage[y]['total'] += 1
            class_coverage[y]['covered'] += int(y in s)
        per_class_cov = []
        for c in range(num_classes):
            n = class_coverage[c]['total']
            per_class_cov.append(class_coverage[c]['covered']/n if n > 0 else float('nan'))
        valid = [x for x in per_class_cov if math.isfinite(x)]
        out[name] = {
            'coverage': sum(covered)/len(covered),
            'mean_set_size': sum(sizes)/len(sizes),
            'tail_coverage_gap': 1.0 - (min(valid) if valid else float('nan')),
            'worst_class_coverage': min(valid) if valid else float('nan'),
            'abstention_rate': sum(1 for s in sets if len(s)==0)/len(sets),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=[5,17,29])
    ap.add_argument('--data-root', default='C:/Users/PC/Documents/Codex/实验/06_主线项目/021_保序预测与分布偏移风险控制/04_数据与划分')
    ap.add_argument('--corruptions', type=int, default=5)
    ap.add_argument('--severity', type=int, default=3)
    ap.add_argument('--max-calibration', type=int, default=5000)
    ap.add_argument('--max-test', type=int, default=10000)
    ap.add_argument('--gain', type=float, default=0.25)
    ap.add_argument('--device', default='auto', choices=['auto','cpu','cuda'])
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    alpha = 1.0 - cfg['data']['nominal_coverage']
    num_classes = 10
    device = select_device(torch, args.device)
    records = []
    for seed in args.seeds:
        seed_everything(seed, torch)
        model = build_resnet18(num_classes=num_classes, pretrained=False, freeze_backbone=True).to(device)
        loaders = cifar10_loaders(args.data_root, seed, 64, 0, args.max_calibration)
        cal_p, cal_y = collect(model, loaders['calibration'], device)
        t_split = calibrate_split_aps(cal_p, cal_y, alpha)
        ts_tail = calibrate_mondrian_aps(cal_p, cal_y, alpha, num_classes)
        thresholds = {
            'baseline': {'t': t_split},
            'tail': {'ts': ts_tail},
            'calibration_guard': {'t': t_split, 'cal_probs': cal_p, 'gain': args.gain},
            'full': {'ts': ts_tail, 't': t_split, 'cal_probs': cal_p, 'gain': args.gain},
        }
        for cond_idx in range(args.corruptions):
            corruption = CORRUPTIONS[cond_idx % len(CORRUPTIONS)]
            ds = CIFAR10CDataset(Path(args.data_root) / 'extracted' / 'CIFAR-10-C', corruption, severity=args.severity, limit=args.max_test)
            loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
            tgt_p, tgt_y = collect(model, loader, device)
            metrics = evaluate(tgt_p, tgt_y, thresholds, num_classes)
            for name, m in metrics.items():
                records.append({'seed': seed, 'corruption': corruption, 'method': name, **m})
    summary = {}
    for name in ['baseline','tail','calibration_guard','full']:
        rows = [r for r in records if r['method'] == name]
        summary[name] = {
            'coverage_mean': statistics.mean(r['coverage'] for r in rows),
            'coverage_std': statistics.pstdev(r['coverage'] for r in rows),
            'tail_coverage_gap_mean': statistics.mean(r['tail_coverage_gap'] for r in rows),
            'tail_coverage_gap_std': statistics.pstdev(r['tail_coverage_gap'] for r in rows),
            'worst_class_coverage_mean': statistics.mean(r['worst_class_coverage'] for r in rows),
            'mean_set_size_mean': statistics.mean(r['mean_set_size'] for r in rows),
            'abstention_rate_mean': statistics.mean(r['abstention_rate'] for r in rows),
        }
    out = {'args': vars(args), 'alpha': alpha, 'records': records, 'summary': summary}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
