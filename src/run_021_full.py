"""021 Full Runner: 19 corruptions + CIFAR-100-C cross-domain.
Based on run_021_gpu.py with manual CIFAR-10 loading to avoid Chinese path issues."""
import argparse, json, math, statistics, random, pickle, time
from pathlib import Path
import yaml
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, Dataset
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights
import sys
sys.path.insert(0, str(Path(__file__).parent))
from shift_cp.conformal import aps_nonconformity, aps_prediction_set, conformal_quantile
from shift_cp.cifar10c import CIFAR10CDataset
from shift_cp.adaptive_aps import calibrate_adaptive_aps, bounded_mondrian_prediction_set

CORRUPTIONS = [
    'gaussian_noise', 'shot_noise', 'impulse_noise', 'defocus_blur', 'glass_blur',
    'motion_blur', 'zoom_blur', 'snow', 'frost', 'fog', 'brightness', 'contrast',
    'elastic_transform', 'pixelate', 'jpeg_compression', 'speckle_noise',
    'spatter', 'saturate', 'gaussian_blur'
]

def entropy(p):
    return -sum(x * math.log(max(x, 1e-12)) for x in p) / math.log(len(p))

def load_cifar10(root):
    root = Path(root) / 'CIFAR_10' / 'cifar-10-batches-py'
    data, labels = [], []
    for i in range(1, 6):
        with open(root / f'data_batch_{i}', 'rb') as f:
            d = pickle.load(f, encoding='bytes')
        data.append(d[b'data'])
        labels.extend(d[b'labels'])
    data = np.concatenate(data).reshape(-1, 3, 32, 32).astype('float32') / 255.0
    labels = np.array(labels, dtype=np.int64)
    return data, labels

class CIFAR10FromNumpy(Dataset):
    def __init__(self, images, labels, transform):
        self.images = images
        self.labels = labels
        self.transform = transform
    def __len__(self): return len(self.labels)
    def __getitem__(self, i):
        img = self.images[i].transpose(1, 2, 0)
        from PIL import Image
        img = Image.fromarray((img * 255).astype(np.uint8))
        return self.transform(img), int(self.labels[i])

def make_loaders(root, seed, max_samples):
    tfm = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    data, labels = load_cifar10(root)
    idx = list(range(len(data)))
    random.Random(seed).shuffle(idx)
    n = min(max_samples, len(data))
    train_idx = idx[:int(n * 0.8)]
    cal_idx = idx[int(n * 0.8):n]
    train_ds = CIFAR10FromNumpy(data[train_idx], labels[train_idx], tfm)
    cal_ds = CIFAR10FromNumpy(data[cal_idx], labels[cal_idx], tfm)
    return train_ds, cal_ds

def collect(model, loader, device):
    probs, labels = [], []
    model.eval()
    with torch.inference_mode():
        for x, y in loader:
            probs.extend(torch.softmax(model(x.to(device)), dim=1).cpu().tolist())
            labels.extend(y.tolist())
    return probs, labels

def mondrian_thresholds(cal_probs, cal_labels, alpha, nc):
    scores = [aps_nonconformity(p, y) for p, y in zip(cal_probs, cal_labels)]
    gt = conformal_quantile(scores, alpha)
    ts = []
    for c in range(nc):
        cs = [aps_nonconformity(p, y) for p, y in zip(cal_probs, cal_labels) if y == c]
        ts.append(conformal_quantile(cs, alpha) if cs else gt)
    return ts, gt

def eval_metrics(sets, labels, nc):
    covered = [int(y in s) for s, y in zip(sets, labels)]
    sizes = [len(s) for s in sets]
    cc = {c: [0, 0] for c in range(nc)}
    for y, s in zip(labels, sets):
        cc[y][1] += 1
        cc[y][0] += int(y in s)
    covs = [cc[c][0] / cc[c][1] if cc[c][1] > 0 else float('nan') for c in range(nc)]
    valid = [x for x in covs if math.isfinite(x)]
    return {
        'coverage': sum(covered) / len(covered),
        'mean_set_size': sum(sizes) / len(sizes),
        'tail_coverage_gap': 1.0 - (min(valid) if valid else float('nan')),
        'worst_class_coverage': min(valid) if valid else float('nan'),
        'abstention_rate': sum(1 for s in sets if len(s) == 0) / len(sets),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=[5, 17, 29])
    ap.add_argument('--data-root', default='C:/Users/PC/Documents/Codex/实验/06_主线项目/021_保序预测与分布偏移风险控制/04_数据与划分')
    ap.add_argument('--severity', type=int, default=3)
    ap.add_argument('--max-samples', type=int, default=12000)
    ap.add_argument('--max-test', type=int, default=10000)
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--gain', type=float, default=0.25)
    ap.add_argument('--max-set-size', type=int, default=5)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--cross-domain', action='store_true', help='Also evaluate on CIFAR-100-C')
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    alpha = 1.0 - cfg['data']['nominal_coverage']
    nc = 10
    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    all_records = []
    start_time = time.time()

    for seed in args.seeds:
        random.seed(seed)
        torch.manual_seed(seed)
        model = resnet18(weights=ResNet18_Weights.DEFAULT)
        for p in model.parameters():
            p.requires_grad = False
        model.fc = nn.Linear(model.fc.in_features, nc)
        model = model.to(device)
        train_ds, cal_ds = make_loaders(args.data_root, seed, args.max_samples)
        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
        opt = torch.optim.Adam(model.fc.parameters(), lr=1e-3)
        crit = nn.CrossEntropyLoss()
        print(f"\n=== Training seed={seed} ===")
        for ep in range(args.epochs):
            model.train()
            total = correct = 0
            ls = 0.0
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = crit(logits, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                ls += loss.item() * y.size(0)
                correct += (logits.argmax(1) == y).sum().item()
                total += y.size(0)
            print(f"  epoch {ep + 1}: loss={ls / total:.4f} acc={correct / total:.4f}")
        for p in model.parameters():
            p.requires_grad = False
        model.eval()
        cal_loader = DataLoader(cal_ds, batch_size=32, shuffle=False, num_workers=0)
        cal_probs, cal_labels = collect(model, cal_loader, device)
        ts_m, gt = mondrian_thresholds(cal_probs, cal_labels, alpha, nc)
        ts_a = calibrate_adaptive_aps(cal_probs, cal_labels, alpha, nc)
        ce = sum(entropy(p) for p in cal_probs) / len(cal_probs)

        # Evaluate on CIFAR-10-C (19 corruptions)
        print(f"\n--- CIFAR-10-C (19 corruptions) ---")
        for corruption in CORRUPTIONS:
            c_ds = CIFAR10CDataset(Path(args.data_root) / 'extracted' / 'CIFAR-10-C',
                                   corruption, severity=args.severity, limit=args.max_test)
            tgt_loader = DataLoader(c_ds, batch_size=32, shuffle=False, num_workers=0)
            tgt_probs, tgt_labels = collect(model, tgt_loader, device)
            b_s = [[i for i, s in enumerate(aps_prediction_set(p, gt)) if s] for p in tgt_probs]
            t_s = [bounded_mondrian_prediction_set(p, ts_a, max_set_size=args.max_set_size) for p in tgt_probs]
            g_s = []
            for p in tgt_probs:
                te = entropy(p)
                t = min(1.0, gt + args.gain * max(0.0, te - ce))
                s = [i for i, s2 in enumerate(aps_prediction_set(p, t)) if s2]
                if not s:
                    s = [int(max(range(len(p)), key=lambda i: p[i]))]
                g_s.append(s)
            f_s = []
            for p in tgt_probs:
                te = entropy(p)
                if te - ce > 0.03:
                    t = min(1.0, gt + args.gain * max(0.0, te - ce))
                    s = [i for i, s2 in enumerate(aps_prediction_set(p, t)) if s2]
                    if not s:
                        s = [int(max(range(len(p)), key=lambda i: p[i]))]
                else:
                    s = bounded_mondrian_prediction_set(p, ts_a, max_set_size=args.max_set_size)
                f_s.append(s)
            for name, S in {'baseline': b_s, 'tail': t_s, 'calibration_guard': g_s, 'full': f_s}.items():
                m = eval_metrics(S, tgt_labels, nc)
                all_records.append({'seed': seed, 'domain': 'CIFAR-10-C', 'corruption': corruption, 'method': name, **m})
                print(f"  {name:20s} {corruption:20s} cov={m['coverage']:.3f} wcc={m['worst_class_coverage']:.3f}")

        # Evaluate on CIFAR-100-C (cross-domain, same corruptions but 100 classes)
        if args.cross_domain:
            print(f"\n--- CIFAR-100-C (cross-domain, 19 corruptions) ---")
            for corruption in CORRUPTIONS:
                c100_ds = CIFAR10CDataset(Path(args.data_root) / 'extracted' / 'CIFAR-100-C',
                                          corruption, severity=args.severity, limit=args.max_test)
                tgt_loader = DataLoader(c100_ds, batch_size=32, shuffle=False, num_workers=0)
                tgt_probs, tgt_labels = collect(model, tgt_loader, device)
                b_s = [[i for i, s in enumerate(aps_prediction_set(p, gt)) if s] for p in tgt_probs]
                t_s = [bounded_mondrian_prediction_set(p, ts_a, max_set_size=args.max_set_size) for p in tgt_probs]
                g_s = []
                for p in tgt_probs:
                    te = entropy(p)
                    t = min(1.0, gt + args.gain * max(0.0, te - ce))
                    s = [i for i, s2 in enumerate(aps_prediction_set(p, t)) if s2]
                    if not s:
                        s = [int(max(range(len(p)), key=lambda i: p[i]))]
                    g_s.append(s)
                f_s = []
                for p in tgt_probs:
                    te = entropy(p)
                    if te - ce > 0.03:
                        t = min(1.0, gt + args.gain * max(0.0, te - ce))
                        s = [i for i, s2 in enumerate(aps_prediction_set(p, t)) if s2]
                        if not s:
                            s = [int(max(range(len(p)), key=lambda i: p[i]))]
                    else:
                        s = bounded_mondrian_prediction_set(p, ts_a, max_set_size=args.max_set_size)
                    f_s.append(s)
                for name, S in {'baseline': b_s, 'tail': t_s, 'calibration_guard': g_s, 'full': f_s}.items():
                    m = eval_metrics(S, tgt_labels, nc)
                    all_records.append({'seed': seed, 'domain': 'CIFAR-100-C', 'corruption': corruption, 'method': name, **m})
                    print(f"  {name:20s} {corruption:20s} cov={m['coverage']:.3f} wcc={m['worst_class_coverage']:.3f}")

    # Summary
    summary = {}
    for domain in set(r['domain'] for r in all_records):
        summary[domain] = {}
        for name in ['baseline', 'tail', 'calibration_guard', 'full']:
            rows = [r for r in all_records if r['method'] == name and r['domain'] == domain]
            if not rows:
                continue
            summary[domain][name] = {k: {
                'mean': statistics.mean(r[k] for r in rows),
                'std': statistics.pstdev(r[k] for r in rows),
                'min': min(r[k] for r in rows),
                'max': max(r[k] for r in rows),
            } for k in ['coverage', 'mean_set_size', 'tail_coverage_gap', 'worst_class_coverage', 'abstention_rate']}

    elapsed = time.time() - start_time
    out = {'args': vars(args), 'alpha': alpha, 'total_time': elapsed, 'records': all_records, 'summary': summary}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')

    print(f"\n=== SUMMARY ({elapsed:.0f}s) ===")
    for domain in sorted(summary.keys()):
        print(f"\n--- {domain} ---")
        for name in ['baseline', 'tail', 'calibration_guard', 'full']:
            if name in summary[domain]:
                s = summary[domain][name]
                print(f"  {name:20s}: cov={s['coverage']['mean']:.3f} wcc={s['worst_class_coverage']['mean']:.3f} gap={s['tail_coverage_gap']['mean']:.3f} sz={s['mean_set_size']['mean']:.2f}")

if __name__ == '__main__':
    main()
