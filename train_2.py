import os
import json
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import pandas as pd
import soundfile as sf
import torchaudio
import torchaudio.transforms as T
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

N_LAYERS = 6

DATASET_CONFIG = {
    "esc50": {"num_classes": 50, "num_folds": 5, "default_root": "ESC-50-master"},
}


class ESC50Raw(Dataset):
    def __init__(self, root, fold_list, augment=False):
        self.audio_dir = os.path.join(root, "audio")
        self.augment = augment
        self.target_sr = 16000
        self.target_length = 80000

        meta = pd.read_csv(os.path.join(root, "meta", "esc50.csv"))
        self.data = meta[meta["fold"].isin(fold_list)].reset_index(drop=True)

    def __len__(self):
        return len(self.data)

    def _load_and_resample(self, path):
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        waveform = torch.from_numpy(data.T)
        if sr != self.target_sr:
            resampler = T.Resample(orig_freq=sr, new_freq=self.target_sr)
            waveform = resampler(waveform)
        return waveform

    def _augment(self, waveform):
        shift = np.random.randint(-8000, 8000)
        waveform = torch.roll(waveform, shift, dims=-1)

        scale = np.random.uniform(0.8, 1.2)
        waveform = waveform * scale

        noise = torch.randn_like(waveform) * 0.005
        waveform = waveform + noise

        return waveform

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        path = os.path.join(self.audio_dir, row["filename"])
        label = row["target"]

        waveform = self._load_and_resample(path)

        if self.augment:
            waveform = self._augment(waveform)

        return waveform, label


def get_dataloaders(root, test_fold, batch_size=32, mode="raw"):
    all_folds = [1, 2, 3, 4, 5]
    train_folds = [f for f in all_folds if f != test_fold]

    print(f"\nCreating {mode} dataloaders (test fold: {test_fold})")
    train_dataset = ESC50Raw(root, train_folds, augment=True)
    test_dataset = ESC50Raw(root, [test_fold], augment=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    return train_loader, test_loader


class SelfAttentionBlock(nn.Module):
    def __init__(self, d_model=256, num_heads=4, ffn_dim=None):
        super().__init__()
        if ffn_dim is None:
            ffn_dim = d_model * 4
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, d_model),
        )

    def forward(self, x):
        h = self.norm1(x)
        out, _ = self.attn(h, h, h)
        x = x + out
        x = x + self.ffn(self.norm2(x))
        return x


class BiMambaBlock(nn.Module):
    def __init__(self, d_model=256, d_state=32, d_conv=4, expand=2):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        from mamba_ssm import Mamba
        self.mamba_forward = Mamba(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        self.mamba_backward = Mamba(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        self.out_proj = nn.Linear(d_model * 2, d_model)

    def forward(self, x):
        residual = x
        h = self.norm(x)

        fwd = self.mamba_forward(h)
        bwd = self.mamba_backward(h.flip(dims=[1])).flip(dims=[1])

        combined = torch.cat([fwd, bwd], dim=-1)
        out = self.out_proj(combined)

        return out + residual


class RawWaveformMamba(nn.Module):
    def __init__(
        self,
        num_classes=50,
        d_model=256,
        d_state=32,
        d_conv=4,
        expand=2,
        n_layers=6,
        patch_size=160,
        patch_stride=160,
        attention_at=(),
        num_heads=4,
    ):
        super().__init__()

        self.patch_embed = nn.Conv1d(
            in_channels=1,
            out_channels=d_model,
            kernel_size=patch_size,
            stride=patch_stride,
        )
        self.input_norm = nn.LayerNorm(d_model)

        ref = BiMambaBlock(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        mamba_params = sum(p.numel() for p in ref.parameters())
        attn_fixed = 4 * d_model**2 + 4 * d_model + 4 * d_model
        ffn_dim = (mamba_params - attn_fixed - d_model) // (2 * d_model + 1)

        self.layers = nn.ModuleList()
        for i in range(n_layers):
            if i in attention_at:
                self.layers.append(SelfAttentionBlock(d_model=d_model, num_heads=num_heads, ffn_dim=ffn_dim))
            else:
                self.layers.append(BiMambaBlock(
                    d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand,
                ))

        self.final_norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x, n_pool_tokens=None):
        x = self.patch_embed(x)
        x = x.transpose(1, 2)
        x = self.input_norm(x)

        for layer in self.layers:
            x = layer(x)

        x = self.final_norm(x)
        x = x[:, :n_pool_tokens, :].mean(dim=1) if n_pool_tokens is not None else x.mean(dim=1)
        logits = self.classifier(x)
        return logits


def mixup(x, y, alpha=0.3):
    if alpha <= 0:
        return x, y, y, 1.0

    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)

    mixed_x = lam * x + (1 - lam) * x[idx]
    y_a, y_b = y, y[idx]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def train_one_epoch(model, loader, optimizer, criterion, device, use_mixup=True, n_pool_tokens=None):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        if use_mixup:
            inputs, targets_a, targets_b, lam = mixup(inputs, targets, alpha=0.3)
            outputs = model(inputs, n_pool_tokens=n_pool_tokens)
            loss = mixup_criterion(criterion, outputs, targets_a, targets_b, lam)

            _, predicted = outputs.max(1)
            correct += (lam * predicted.eq(targets_a).sum().item()
                        + (1 - lam) * predicted.eq(targets_b).sum().item())
        else:
            outputs = model(inputs, n_pool_tokens=n_pool_tokens)
            loss = criterion(outputs, targets)
            _, predicted = outputs.max(1)
            correct += predicted.eq(targets).sum().item()

        total += targets.size(0)
        total_loss += loss.item()

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

    avg_loss = total_loss / len(loader)
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


@torch.no_grad()
def evaluate(model, loader, criterion, device, n_pool_tokens=None):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        outputs = model(inputs, n_pool_tokens=n_pool_tokens)
        loss = criterion(outputs, targets)

        _, predicted = outputs.max(1)
        correct += predicted.eq(targets).sum().item()
        total += targets.size(0)
        total_loss += loss.item()

    avg_loss = total_loss / len(loader)
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


def train_model(model, train_loader, test_loader, device, epochs=100, lr=3e-4):
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_acc = 0
    history = []

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0

        if test_acc > best_acc:
            best_acc = test_acc

        history.append({
            "epoch": epoch,
            "train_acc": train_acc,
            "test_acc": test_acc,
        })

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}/{epochs} | Train: {train_acc:.1f}% | Test: {test_acc:.1f}% | Best: {best_acc:.1f}% | {elapsed:.1f}s")

    return best_acc, history


def save_training_plot(results, output_dir="plots"):
    os.makedirs(output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    colors = {"pure_mamba": "#2196F3", "hybrid": "#F44336", "pure_attention": "#4CAF50"}
    labels = {"pure_mamba": "Pure Mamba", "hybrid": "Hybrid (HELIX)", "pure_attention": "Pure Attention"}
    
    for name, history_data in results.items():
        history = history_data.get("history", [])
        if not history:
            continue
        epochs = [h["epoch"] for h in history]
        train_accs = [h["train_acc"] for h in history]
        test_accs = [h["test_acc"] for h in history]
        
        color = colors.get(name, "#999")
        label = labels.get(name, name)
        
        axes[0].plot(epochs, train_accs, color=color, label=f"{label} (Train)", linewidth=2, linestyle="--")
        axes[0].plot(epochs, test_accs, color=color, label=f"{label} (Test)", linewidth=2)
    
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("Training & Test Accuracy Curves")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    model_names = [labels.get(k, k) for k in results.keys() if "history" in results[k]]
    accs = [results[k]["best_acc"] for k in results.keys() if "history" in results[k]]
    bar_colors = [colors.get(k, "#999") for k in results.keys() if "history" in results[k]]
    
    if accs:
        bars = axes[1].bar(model_names, accs, color=bar_colors, alpha=0.85, edgecolor="black")
        for bar, acc in zip(bars, accs):
            axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                        f"{acc:.1f}%", ha="center", va="bottom", fontweight="bold")
        
        axes[1].set_ylabel("Best Test Accuracy (%)")
        axes[1].set_title("Final Model Comparison (ESC-50 Fold 1)")
        axes[1].grid(True, axis="y", alpha=0.3)
        axes[1].set_ylim(0, max(accs) * 1.15)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/training_curves.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Plot saved to {output_dir}/training_curves.png")


def main():
    parser = argparse.ArgumentParser(description="HELIX ESC-50 Training")
    parser.add_argument("--data_root", type=str, default="ESC-50-master")
    parser.add_argument("--test_fold", type=int, default=1, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--model", type=str, default="all",
                        choices=["pure_mamba", "hybrid", "pure_attention", "all"])
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
        print(f"Using GPU: {torch.cuda.get_device_name(args.gpu)}")
    else:
        device = torch.device("cpu")
        print("WARNING: Running on CPU")

    if not os.path.exists(args.data_root):
        print(f"\nERROR: ESC-50 not found at '{args.data_root}'")
        print("\nTo download:")
        print("  git clone https://github.com/karolpiczak/ESC-50.git ESC-50-master")
        return

    train_loader, test_loader = get_dataloaders(args.data_root, args.test_fold, args.batch_size)

    results = {}

    if args.model in ["pure_mamba", "all"]:
        print("\n" + "="*60)
        print("Training Pure Mamba (6 BiMamba layers)")
        print("="*60)

        model_pure_mamba = RawWaveformMamba(
            num_classes=50,
            n_layers=N_LAYERS,
            attention_at=()
        ).to(device)

        param_count = sum(p.numel() for p in model_pure_mamba.parameters())
        print(f"Parameters: {param_count:,}")

        best_acc_pure_mamba, history_pure_mamba = train_model(
            model_pure_mamba, train_loader, test_loader, device, args.epochs, args.lr
        )
        print(f"\n*** Pure Mamba Best Accuracy: {best_acc_pure_mamba:.1f}% ***")
        results["pure_mamba"] = {"best_acc": best_acc_pure_mamba, "history": history_pure_mamba}

    if args.model in ["hybrid", "all"]:
        print("\n" + "="*60)
        print("Training Hybrid (5 BiMamba + Layer 4 = Attention)")
        print("="*60)

        model_hybrid = RawWaveformMamba(
            num_classes=50,
            n_layers=N_LAYERS,
            attention_at=(3,),
            num_heads=4
        ).to(device)

        param_count = sum(p.numel() for p in model_hybrid.parameters())
        print(f"Parameters: {param_count:,}")

        best_acc_hybrid, history_hybrid = train_model(
            model_hybrid, train_loader, test_loader, device, args.epochs, args.lr
        )
        print(f"\n*** Hybrid Best Accuracy: {best_acc_hybrid:.1f}% ***")
        results["hybrid"] = {"best_acc": best_acc_hybrid, "history": history_hybrid}

    if args.model in ["pure_attention", "all"]:
        print("\n" + "="*60)
        print("Training Pure Attention (6 attention layers)")
        print("="*60)

        model_pure_attention = RawWaveformMamba(
            num_classes=50,
            n_layers=N_LAYERS,
            attention_at=tuple(range(N_LAYERS)),
            num_heads=4
        ).to(device)

        param_count = sum(p.numel() for p in model_pure_attention.parameters())
        print(f"Parameters: {param_count:,}")

        best_acc_pure_attention, history_pure_attention = train_model(
            model_pure_attention, train_loader, test_loader, device, args.epochs, args.lr
        )
        print(f"\n*** Pure Attention Best Accuracy: {best_acc_pure_attention:.1f}% ***")
        results["pure_attention"] = {"best_acc": best_acc_pure_attention, "history": history_pure_attention}

    if args.model == "all":
        print("\n" + "="*60)
        print("FINAL RESULTS - ESC-50 Fold 1 (100 epochs, raw waveform)")
        print("="*60)
        print(f"\n| Model              | Best Accuracy |")
        print(f"|--------------------|---------------|")
        print(f"| Pure Mamba         | {results['pure_mamba']['best_acc']:.1f}%        |")
        print(f"| Hybrid (HELIX)     | {results['hybrid']['best_acc']:.1f}%        |")
        print(f"| Pure Attention     | {results['pure_attention']['best_acc']:.1f}%        |")
        print("\n" + "="*60)

    os.makedirs("results", exist_ok=True)
    with open("results/helix_esc50_results.json", "w") as f:
        json.dump({k: {"best_acc": v["best_acc"]} for k, v in results.items()}, f, indent=2)
    print("\nResults saved to results/helix_esc50_results.json")
    
    save_training_plot(results)


if __name__ == "__main__":
    main()
