import argparse, json, math, statistics, random
from pathlib import Path
import yaml
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from shift_cp.conformal import aps_nonconformity, aps_prediction_set, conformal_quantile
from shift_cp.cifar10c import CIFAR10CDataset
from shift_cp.adaptive_aps import calibrate_adaptive_aps, bounded_mondrian_prediction_set

torch.backends.cudnn.enabled = False

CORRUPTIONS = ['gaussian_noise','shot_noise','impulse_noise','defocus_blur','glass_blur','motion_blur','zoom_blur',
    'snow','frost','fog','brightness','contrast','elastic_transform','pixelate','jpeg_compression',
    'speckle_noise','spatter','saturate','gaussian_blur']


def entropy(p):
    return -sum(x*math.log(max(x,1e-12)) for x in p)/math.log(len(p))


class SmallCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(128, num_classes)
    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


def make_loaders(root, seed, max_samples):
    tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.4914,0.4822,0.4465),(0.2470,0.2435,0.2616))])
    ds = datasets.CIFAR10(root=root, train=True, transform=tfm, download=True)
    idx = list(range(len(ds))); random.Random(seed).shuffle(idx)
    n = min(max_samples, len(ds))
    train_idx = idx[:int(n*0.8)]
    cal_idx = idx[int(n*0.8):n]
    return Subset(ds, train_idx), Subset(ds, cal_idx)


def collect(model, loader, device):
    probs, labels = [], []
    model.eval()
    with torch.inference_mode():
        for x, y in loader:
            probs.extend(torch.softmax(model(x.to(device)), dim=1).cpu().tolist()); labels.extend(y.tolist())
    return probs, labels


def mondrian_thresholds(cal_probs, cal_labels, alpha, num_classes):
    scores = [aps_nonconformity(p,y) for p,y in zip(cal_probs, cal_labels)]
    global_t = conformal_quantile(scores, alpha)
    ts = []
    for c in range(num_classes):
        cs = [aps_nonconformity(p,y) for p,y in zip(cal_probs, cal_labels) if y==c]
        ts.append(conformal_quantile(cs, alpha) if cs else global_t)
    return ts, global_t


def robust_guard(cal_probs, test_probs, base_t, gain=0.25):
    ce = sum(entropy(p) for p in cal_probs)/len(cal_probs)
    sets = []
    for p in test_probs:
        te = entropy(p)
        t = min(1.0, base_t + gain*max(0.0, te-ce))
        s = [i for i,s2 in enumerate(aps_prediction_set(p,t)) if s2]
        if not s: s = [int(max(range(len(p)), key=lambda i:p[i]))]
        sets.append(s)
    return sets


def eval_metrics(sets, labels, num_classes):
    covered = [int(y in s) for s,y in zip(sets,labels)]
    sizes = [len(s) for s in sets]
    cc = {c:[0,0] for c in range(num_classes)}
    for y,s in zip(labels,sets):
        cc[y][1]+=1; cc[y][0]+=int(y in s)
    covs = [cc[c][0]/cc[c][1] if cc[c][1]>0 else float('nan') for c in range(num_classes)]
    valid = [x for x in covs if math.isfinite(x)]
    return {
        'coverage': sum(covered)/len(covered),
        'mean_set_size': sum(sizes)/len(sizes),
        'tail_coverage_gap': 1.0-(min(valid) if valid else float('nan')),
        'worst_class_coverage': min(valid) if valid else float('nan'),
        'abstention_rate': sum(1 for s in sets if len(s)==0)/len(sets),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=[5,17,29])
    ap.add_argument('--data-root', default='C:/Users/PC/Documents/Codex/实验/06_主线项目/021_保序预测与分布偏移风险控制/04_数据与划分')
    ap.add_argument('--corruptions', type=int, default=5)
    ap.add_argument('--severity', type=int, default=3)
    ap.add_argument('--max-samples', type=int, default=8000)
    ap.add_argument('--max-test', type=int, default=5000)
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--gain', type=float, default=0.25)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    alpha = 1.0 - cfg['data']['nominal_coverage']
    num_classes = 10
    device = torch.device('cpu')
    records = []
    for seed in args.seeds:
        random.seed(seed); torch.manual_seed(seed)
        model = SmallCNN(num_classes).to(device)
        train_ds, cal_ds = make_loaders(args.data_root, seed, args.max_samples)
        train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=0)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        crit = nn.CrossEntropyLoss()
        print(f"Training seed={seed}...")
        for ep in range(args.epochs):
            model.train(); total=correct=0; ls=0.0
            for x,y in train_loader:
                logits = model(x); loss = crit(logits, y)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                ls += loss.item()*y.size(0); correct += (logits.argmax(1)==y).sum().item(); total += y.size(0)
            print(f"  epoch {ep+1}: loss={ls/total:.4f} acc={correct/total:.4f}")
        for p in model.parameters(): p.requires_grad = False
        model.eval()
        cal_loader = DataLoader(cal_ds, batch_size=64, shuffle=False, num_workers=0)
        cal_probs, cal_labels = collect(model, cal_loader, device)
        ts_mondrian, global_t = mondrian_thresholds(cal_probs, cal_labels, alpha, num_classes)
        ts_adapt = calibrate_adaptive_aps(cal_probs, cal_labels, alpha, num_classes)
        ce = sum(entropy(p) for p in cal_probs)/len(cal_probs)
        for ci in range(args.corruptions):
            corruption = CORRUPTIONS[ci % len(CORRUPTIONS)]
            c_ds = CIFAR10CDataset(Path(args.data_root)/'extracted'/'CIFAR-10-C', corruption, severity=args.severity, limit=args.max_test)
            tgt_loader = DataLoader(c_ds, batch_size=64, shuffle=False, num_workers=0)
            tgt_probs, tgt_labels = collect(model, tgt_loader, device)
            baseline_s = [[i for i,s in enumerate(aps_prediction_set(p, global_t)) if s] for p in tgt_probs]
            tail_s = [bounded_mondrian_prediction_set(p, ts_adapt, max_set_size=5) for p in tgt_probs]
            guard_s = []
            for p in tgt_probs:
                te = entropy(p)
                t = min(1.0, global_t + args.gain*max(0.0, te-ce))
                s = [i for i,s2 in enumerate(aps_prediction_set(p,t)) if s2]
                if not s: s = [int(max(range(len(p)), key=lambda i:p[i]))]
                guard_s.append(s)
            full_s = []
            for p in tgt_probs:
                te = entropy(p)
                if te - ce > 0.05:
                    t = min(1.0, global_t + args.gain*max(0.0, te-ce))
                    s = [i for i,s2 in enumerate(aps_prediction_set(p,t)) if s2]
                    if not s: s = [int(max(range(len(p)), key=lambda i:p[i]))]
                else:
                    s = bounded_mondrian_prediction_set(p, ts_adapt, max_set_size=5)
                full_s.append(s)
            sets = {'baseline':baseline_s, 'tail':tail_s, 'calibration_guard':guard_s, 'full':full_s}
            for name,S in sets.items():
                m = eval_metrics(S, tgt_labels, num_classes)
                records.append({'seed':seed,'corruption':corruption,'method':name,**m})
                print(f"  {name:20s} {corruption:20s} cov={m['coverage']:.3f} gap={m['tail_coverage_gap']:.3f} wcc={m['worst_class_coverage']:.3f}")
    summary = {}
    for name in ['baseline','tail','calibration_guard','full']:
        rows = [r for r in records if r['method']==name]
        summary[name] = {k: {'mean':statistics.mean(r[k] for r in rows), 'std':statistics.pstdev(r[k] for r in rows)} for k in ['coverage','mean_set_size','tail_coverage_gap','worst_class_coverage','abstention_rate']}
    out = {'args':vars(args),'alpha':alpha,'records':records,'summary':summary}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
if __name__=='__main__':
    main()
