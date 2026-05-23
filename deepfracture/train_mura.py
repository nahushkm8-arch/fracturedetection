"""
train_mura.py
─────────────────────────────────────────────────────────────────────────────
MURA training pipeline for DeepFracture (DenseNet169).

Two-phase fine-tuning for >90 % accuracy:
  Phase 1 — Warmup  : freeze backbone, train only the classifier head.
  Phase 2 — Finetune: unfreeze all layers with differential learning rates
                      (backbone LR << classifier LR).

MURA dataset layout expected at ~/Downloads/MURA-v1/:
  train/  XR_ELBOW | XR_FINGER | XR_FOREARM | XR_HAND |
          XR_HUMERUS | XR_SHOULDER | XR_WRIST
    └── patient<ID>/
          └── study<N>_<positive|negative>/
                └── image*.png

Label encoding:
  *_positive → abnormal / fractured → class 0  ("Fractured")
  *_negative → normal               → class 1  ("Normal")

Usage:
  python train_mura.py                         # full training, all body parts
  python train_mura.py --subset 0.3            # 30 % of data (faster smoke-test)
  python train_mura.py --body_part XR_WRIST    # single body part
"""

import os
import sys
import copy
import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import DeepFractureModel, BaselineCNN, EfficientNetModel
from utils import CLAHETransform

MURA_ROOT  = Path.home() / "Downloads" / "MURA-v1"
SCRIPT_DIR = Path(__file__).parent
BODY_PARTS = [
    "XR_ELBOW", "XR_FINGER", "XR_FOREARM",
    "XR_HAND",  "XR_HUMERUS", "XR_SHOULDER", "XR_WRIST",
]


# ─── Dataset ─────────────────────────────────────────────────────────────────

class MURADataset(Dataset):
    """
    Reads MURA images directly from the folder hierarchy.
    Label is inferred from the study folder name suffix:
      *_positive → 0  (Fractured / abnormal)
      *_negative → 1  (Normal)
    """

    def __init__(self, root: Path, split: str = "train",
                 body_parts=None, subset: float = 1.0,
                 transform=None, seed: int = 42):
        self.transform = transform
        self.samples   = []
        self.classes   = ["Fractured", "Normal"]

        if body_parts is None:
            body_parts = BODY_PARTS

        split_dir = root / split
        for bp in body_parts:
            bp_dir = split_dir / bp
            if not bp_dir.exists():
                print(f"  [warn] {bp_dir} not found — skipping.")
                continue
            for patient_dir in sorted(bp_dir.iterdir()):
                if not patient_dir.is_dir():
                    continue
                for study_dir in sorted(patient_dir.iterdir()):
                    if not study_dir.is_dir():
                        continue
                    name = study_dir.name.lower()
                    if   name.endswith("positive"): label = 0
                    elif name.endswith("negative"):  label = 1
                    else: continue
                    for ext in ("*.png", "*.jpg"):
                        for img_file in study_dir.glob(ext):
                            self.samples.append((img_file, label))

        if subset < 1.0:
            rng = random.Random(seed)
            k   = max(1, int(len(self.samples) * subset))
            self.samples = rng.sample(self.samples, k)

        n_frac   = sum(1 for _, l in self.samples if l == 0)
        n_normal = sum(1 for _, l in self.samples if l == 1)
        print(f"  [{split}] {len(self.samples):,} images  |  "
              f"Fractured={n_frac:,}  Normal={n_normal:,}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


# ─── Transforms ──────────────────────────────────────────────────────────────

def get_mura_transforms(is_train: bool):
    """CLAHE + augmentation pipeline tuned for X-ray images."""
    base = [transforms.Resize((224, 224)), CLAHETransform()]
    aug  = (
        [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.3),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
        ]
        if is_train else []
    )
    return transforms.Compose(
        base + aug + [
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                  [0.229, 0.224, 0.225]),
        ]
    )


# ─── Helpers ─────────────────────────────────────────────────────────────────

def compute_class_weights(dataset: MURADataset, device):
    labels  = np.array([lbl for _, lbl in dataset.samples])
    counts  = np.bincount(labels)
    weights = len(labels) / (len(counts) * counts)
    print(f"  Class weights → Fractured: {weights[0]:.4f}  Normal: {weights[1]:.4f}")
    return torch.FloatTensor(weights).to(device)


def run_epoch(model, loader, criterion, device, is_train, optimizer=None):
    """Single training or validation pass. Returns (avg_loss, accuracy)."""
    if is_train:
        model.train()
    else:
        model.eval()

    total_loss = total_correct = 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)

        if is_train:
            optimizer.zero_grad()
            out  = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            # Gradient clipping prevents large updates from destabilising fine-tuning
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        else:
            with torch.no_grad():
                out  = model(imgs)
                loss = criterion(out, labels)

        total_loss    += loss.item() * imgs.size(0)
        total_correct += (out.argmax(1) == labels).sum().item()

    n = len(loader.dataset)
    return total_loss / n, total_correct / n


def _save_misclassified(imgs_batch, labels_batch, preds_batch, classes, model_key, max_saved=60):
    """Unnormalise and save misclassified images for error analysis in the app."""
    error_dir = SCRIPT_DIR / f"error_analysis_{model_key}"
    error_dir.mkdir(exist_ok=True)
    existing = len(list(error_dir.glob("*.jpg")))
    if existing >= max_saved:
        return

    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])

    for i in range(len(preds_batch)):
        if existing >= max_saved:
            break
        if preds_batch[i] != labels_batch[i]:
            img = imgs_batch[i].cpu().numpy().transpose(1, 2, 0)
            img = np.clip(std * img + mean, 0, 1)
            img = (img * 255).astype(np.uint8)
            true_lbl = classes[labels_batch[i]]
            pred_lbl = classes[preds_batch[i]]
            fname = error_dir / f"true_{true_lbl}_pred_{pred_lbl}_{existing}.jpg"
            Image.fromarray(img).save(str(fname))
            existing += 1


def evaluate(model, loader, device, classes, model_key="resnet", tag="val"):
    """Full evaluation: classification report, confusion matrix, ROC curve, error analysis."""
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            out   = model(imgs)
            probs = torch.softmax(out, dim=1)
            preds = out.argmax(1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 0].cpu().numpy())  # P(Fractured)
            # Save misclassified images for the app's Error Analysis tab
            _save_misclassified(
                imgs, labels.cpu().numpy(), preds.cpu().numpy(),
                classes, model_key
            )

    print(f"\n{'─'*50}\nEvaluation [{tag}]")
    print(classification_report(all_labels, all_preds, target_names=classes))

    cm = confusion_matrix(all_labels, all_preds)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        print(f"  Sensitivity: {tp/(tp+fn+1e-8):.4f}   "
              f"Specificity: {tn/(tn+fp+1e-8):.4f}")

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.title(f'Confusion Matrix (MURA {model_key})')
    plt.tight_layout()
    plt.savefig(SCRIPT_DIR / f'confusion_matrix_{model_key}.png')
    plt.close()

    fpr, tpr, _ = roc_curve(all_labels, all_probs, pos_label=0)
    roc_auc     = auc(fpr, tpr)
    print(f"  AUC: {roc_auc:.4f}")

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2,
             label=f'ROC (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], 'navy', lw=2, linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve (MURA {model_key})')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(SCRIPT_DIR / f'roc_curve_{model_key}.png')
    plt.close()

    return float(np.mean(np.array(all_preds) == np.array(all_labels)))


# ─── Training ────────────────────────────────────────────────────────────────

def _make_loaders(train_ds, val_ds, batch_size):
    pin_mem   = torch.cuda.is_available()
    n_workers = min(4, os.cpu_count() or 0)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=n_workers, pin_memory=pin_mem,
        persistent_workers=(n_workers > 0),
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=n_workers, pin_memory=pin_mem,
        persistent_workers=(n_workers > 0),
    )
    return train_loader, val_loader


def train_densenet(args, train_ds, val_ds, device, criterion):
    """Two-phase DenseNet169 fine-tuning pipeline."""
    model     = DeepFractureModel(num_classes=2, freeze_layers=False).to(device)
    model.freeze_backbone()
    save_path = SCRIPT_DIR / "best_resnet.pth"
    best_acc  = 0.0
    best_wts  = copy.deepcopy(model.state_dict())

    train_loader, val_loader = _make_loaders(train_ds, val_ds, args.batch_size)

    # ── Phase 1: Warmup (classifier only) ────────────────────────────────────
    print(f"\n{'─'*60}")
    print(f"  Phase 1: Warmup — classifier head only "
          f"({args.warmup_epochs} epochs, LR=1e-3)")
    print(f"{'─'*60}")

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-3, weight_decay=1e-4,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.warmup_epochs, eta_min=1e-5
    )
    for epoch in range(1, args.warmup_epochs + 1):
        _, train_acc = run_epoch(model, train_loader, criterion, device, True, optimizer)
        _, val_acc   = run_epoch(model, val_loader,   criterion, device, False)
        scheduler.step()
        print(f"  [P1 {epoch:02d}/{args.warmup_epochs}]  "
              f"train_acc={train_acc:.4f}  val_acc={val_acc:.4f}  "
              f"lr={optimizer.param_groups[0]['lr']:.2e}", flush=True)
        if val_acc > best_acc:
            best_acc = val_acc
            best_wts = copy.deepcopy(model.state_dict())
            torch.save(best_wts, save_path)
            print(f"    ✓ New best saved  (val_acc={best_acc:.4f})")

    # ── Phase 2: Full fine-tuning (differential LR) ──────────────────────────
    print(f"\n{'─'*60}")
    print(f"  Phase 2: Full fine-tune — all layers ({args.epochs} epochs)")
    print(f"  backbone LR={args.lr*0.1:.1e}  classifier LR={args.lr:.1e}")
    print(f"{'─'*60}")

    model.unfreeze_all()
    classifier_ids    = {id(p) for p in model.model.classifier.parameters()}
    backbone_params   = [p for p in model.parameters() if id(p) not in classifier_ids]
    classifier_params = list(model.model.classifier.parameters())

    optimizer = optim.Adam(
        [{'params': backbone_params,   'lr': args.lr * 0.1},
         {'params': classifier_params, 'lr': args.lr}],
        weight_decay=1e-4,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-7
    )
    for epoch in range(1, args.epochs + 1):
        _, train_acc = run_epoch(model, train_loader, criterion, device, True, optimizer)
        _, val_acc   = run_epoch(model, val_loader,   criterion, device, False)
        scheduler.step()
        print(f"  [P2 {epoch:02d}/{args.epochs}]  "
              f"train_acc={train_acc:.4f}  val_acc={val_acc:.4f}  "
              f"bb_lr={optimizer.param_groups[0]['lr']:.2e}  "
              f"cls_lr={optimizer.param_groups[1]['lr']:.2e}", flush=True)
        if val_acc > best_acc:
            best_acc = val_acc
            best_wts = copy.deepcopy(model.state_dict())
            torch.save(best_wts, save_path)
            print(f"    ✓ New best saved  (val_acc={best_acc:.4f})")

    print(f"\n  Training complete.  Best val accuracy: {best_acc:.4f}")
    print(f"  Model saved → {save_path}")
    model.load_state_dict(best_wts)
    evaluate(model, val_loader, device, train_ds.classes, "resnet", "MURA Val")


def train_efficientnet(args, train_ds, val_ds, device, criterion):
    """Two-phase fine-tuning for EfficientNet-B0 — mirrors DenseNet strategy."""
    model     = EfficientNetModel(num_classes=2, freeze_layers=False).to(device)
    model.freeze_backbone()
    save_path = SCRIPT_DIR / "best_baseline.pth"   # app loads this for the second slot
    best_acc  = 0.0
    best_wts  = copy.deepcopy(model.state_dict())

    train_loader, val_loader = _make_loaders(train_ds, val_ds, args.batch_size)

    # ── Phase 1: Warmup (classifier only) ────────────────────────────────────
    print(f"\n{'─'*60}")
    print(f"  Phase 1: Warmup — classifier head only "
          f"({args.warmup_epochs} epochs, LR=1e-3)")
    print(f"{'─'*60}")

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-3, weight_decay=1e-4,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.warmup_epochs, eta_min=1e-5
    )
    for epoch in range(1, args.warmup_epochs + 1):
        _, train_acc = run_epoch(model, train_loader, criterion, device, True, optimizer)
        _, val_acc   = run_epoch(model, val_loader,   criterion, device, False)
        scheduler.step()
        print(f"  [P1 {epoch:02d}/{args.warmup_epochs}]  "
              f"train_acc={train_acc:.4f}  val_acc={val_acc:.4f}  "
              f"lr={optimizer.param_groups[0]['lr']:.2e}", flush=True)
        if val_acc > best_acc:
            best_acc = val_acc
            best_wts = copy.deepcopy(model.state_dict())
            torch.save(best_wts, save_path)
            print(f"    ✓ New best saved  (val_acc={best_acc:.4f})")

    # ── Phase 2: Full fine-tuning ─────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print(f"  Phase 2: Full fine-tune — all layers ({args.epochs} epochs)")
    print(f"  backbone LR={args.lr*0.1:.1e}  classifier LR={args.lr:.1e}")
    print(f"{'─'*60}")

    model.unfreeze_all()
    classifier_ids    = {id(p) for p in model.model.classifier.parameters()}
    backbone_params   = [p for p in model.parameters() if id(p) not in classifier_ids]
    classifier_params = list(model.model.classifier.parameters())

    optimizer = optim.Adam(
        [{'params': backbone_params,   'lr': args.lr * 0.1},
         {'params': classifier_params, 'lr': args.lr}],
        weight_decay=1e-4,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-7
    )
    for epoch in range(1, args.epochs + 1):
        _, train_acc = run_epoch(model, train_loader, criterion, device, True, optimizer)
        _, val_acc   = run_epoch(model, val_loader,   criterion, device, False)
        scheduler.step()
        print(f"  [P2 {epoch:02d}/{args.epochs}]  "
              f"train_acc={train_acc:.4f}  val_acc={val_acc:.4f}  "
              f"bb_lr={optimizer.param_groups[0]['lr']:.2e}  "
              f"cls_lr={optimizer.param_groups[1]['lr']:.2e}", flush=True)
        if val_acc > best_acc:
            best_acc = val_acc
            best_wts = copy.deepcopy(model.state_dict())
            torch.save(best_wts, save_path)
            print(f"    ✓ New best saved  (val_acc={best_acc:.4f})")

    print(f"\n  Training complete.  Best val accuracy: {best_acc:.4f}")
    print(f"  Model saved → {save_path}")
    model.load_state_dict(best_wts)
    evaluate(model, val_loader, device, train_ds.classes, "baseline", "MURA Val")


def train_mura(args):
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    model_label = "DenseNet169" if args.model == "densenet" else "Baseline CNN"
    print(f"\n{'═'*60}")
    print(f"  DeepFracture — MURA Training ({model_label})")
    print(f"  Device   : {device}")
    print(f"  Batch    : {args.batch_size}   LR: {args.lr}")
    print(f"  Subset   : {args.subset*100:.0f}%   Parts: {args.body_part or 'ALL'}")
    print(f"{'═'*60}\n")

    body_parts = [args.body_part] if args.body_part else None

    print("Loading MURA dataset …")
    train_ds = MURADataset(MURA_ROOT, "train", body_parts,
                           args.subset, get_mura_transforms(True))
    val_ds   = MURADataset(MURA_ROOT, "valid", body_parts,
                           1.0,         get_mura_transforms(False))

    class_weights = compute_class_weights(train_ds, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)

    if args.eval_only:
        # Load best saved weights and run evaluation + error analysis only
        if args.model == "densenet":
            model = DeepFractureModel(num_classes=2, freeze_layers=False).to(device)
            weight_path = SCRIPT_DIR / "best_resnet.pth"
            model_key   = "resnet"
        else:
            model = BaselineCNN(num_classes=2).to(device)
            weight_path = SCRIPT_DIR / "best_baseline.pth"
            model_key   = "baseline"

        if not weight_path.exists():
            print(f"  ERROR: {weight_path} not found. Train first.")
            return

        model.load_state_dict(torch.load(weight_path, map_location=device, weights_only=True))
        print(f"  Loaded weights from {weight_path}")

        # Clear stale error analysis images before regenerating
        error_dir = SCRIPT_DIR / f"error_analysis_{model_key}"
        if error_dir.exists():
            for f in error_dir.glob("*.jpg"):
                f.unlink()
            print(f"  Cleared old error analysis images in {error_dir}")

        _, val_loader = _make_loaders(train_ds, val_ds, args.batch_size)
        evaluate(model, val_loader, device, train_ds.classes, model_key, "Eval Only")
        return

    if args.model == "densenet":
        train_densenet(args, train_ds, val_ds, device, criterion)
    else:
        train_efficientnet(args, train_ds, val_ds, device, criterion)


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train DeepFracture on MURA dataset"
    )
    parser.add_argument("--model",         type=str,   default="densenet",
                        choices=["densenet", "efficientnet"],
                        help="Model to train: densenet (default) or efficientnet")
    parser.add_argument("--warmup_epochs", type=int,   default=5,
                        help="DenseNet warmup epochs / shared for total baseline budget")
    parser.add_argument("--epochs",        type=int,   default=15,
                        help="Fine-tune epochs for DenseNet (default 15)")
    parser.add_argument("--batch_size",    type=int,   default=16,
                        help="Batch size (default 16)")
    parser.add_argument("--lr",            type=float, default=1e-4,
                        help="Classifier LR (default 1e-4)")
    parser.add_argument("--subset",        type=float, default=1.0,
                        help="Fraction of train data to use (default 1.0)")
    parser.add_argument("--body_part",     type=str,   default=None,
                        choices=BODY_PARTS,
                        help="Train on a single body part (default: all)")
    parser.add_argument("--eval_only",     action="store_true",
                        help="Skip training — load best saved weights and run evaluation + error analysis")
    args = parser.parse_args()
    train_mura(args)
