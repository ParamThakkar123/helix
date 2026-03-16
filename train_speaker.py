import os
import json
import time
import argparse
import warnings
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import soundfile as sf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.environ['TORCH_CUDNN_V8_API_ENABLED'] = '0'
warnings.filterwarnings('ignore')

N_LAYERS = 6


class SpeakerRecognitionDataset(Dataset):
    def __init__(self, root, split="train", augment=False):
        self.root = root
        self.split = split
        self.augment = augment
        self.target_sr = 16000
        self.target_length = 16000
        
        self.audio_dir = os.path.join(root, split) if os.path.exists(os.path.join(root, split)) else root
        
        if not os.path.exists(self.audio_dir):
            self.audio_dir = root
        
        speaker_dirs = [d for d in os.listdir(self.audio_dir) 
                        if os.path.isdir(os.path.join(self.audio_dir, d)) and not d.startswith('.')]
        
        self.speaker_to_idx = {spk: idx for idx, spk in enumerate(sorted(speaker_dirs))}
        self.num_classes = len(self.speaker_to_idx)
        
        self.audio_files = []
        self.labels = []
        
        for speaker in speaker_dirs:
            speaker_path = os.path.join(self.audio_dir, speaker)
            for audio_file in os.listdir(speaker_path):
                if audio_file.endswith(('.wav', '.flac', '.mp3')):
                    self.audio_files.append(os.path.join(speaker_path, audio_file))
                    self.labels.append(self.speaker_to_idx[speaker])
        
        valid_files = []
        valid_labels = []
        for f, l in zip(self.audio_files, self.labels):
            waveform = self._load_and_resample(f)
            if waveform is not None:
                valid_files.append(f)
                valid_labels.append(l)
        
        self.audio_files = valid_files
        self.labels = valid_labels
        
        print(f"Loaded {len(self.audio_files)} audio files from {self.num_classes} speakers")
    
    def __len__(self):
        return len(self.audio_files)
    
    def _load_and_resample(self, path):
        try:
            data, sr = sf.read(path, dtype="float32", always_2d=True)
            waveform = torch.from_numpy(data.T)
            
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            
            if sr != self.target_sr:
                waveform = self._resample_waveform(waveform, sr, self.target_sr)
            
            return waveform
        except Exception as e:
            return None
    
    def _resample_waveform(self, waveform, orig_sr, target_sr):
        if orig_sr == target_sr:
            return waveform
        num_samples = int(len(waveform[0]) * target_sr / orig_sr)
        waveform = torch.nn.functional.interpolate(
            waveform.unsqueeze(0), 
            size=num_samples, 
            mode='linear', 
            align_corners=False
        ).squeeze(0)
        return waveform
    
    def _pad_or_truncate(self, waveform):
        if waveform.shape[1] < self.target_length:
            padding = self.target_length - waveform.shape[1]
            waveform = torch.nn.functional.pad(waveform, (0, padding))
        elif waveform.shape[1] > self.target_length:
            waveform = waveform[:, :self.target_length]
        return waveform
    
    def _augment(self, waveform):
        shift = np.random.randint(-1600, 1600)
        waveform = torch.roll(waveform, shift, dims=-1)
        
        scale = np.random.uniform(0.8, 1.2)
        waveform = waveform * scale
        
        noise = torch.randn_like(waveform) * 0.005
        waveform = waveform + noise
        
        return waveform
    
    def __getitem__(self, idx):
        path = self.audio_files[idx]
        label = self.labels[idx]
        
        waveform = self._load_and_resample(path)
        if waveform is None:
            waveform = torch.zeros(1, self.target_length)
        else:
            waveform = self._pad_or_truncate(waveform)
        
        if self.augment:
            waveform = self._augment(waveform)
        
        return waveform, label


def get_dataloaders(root, test_fold=None, batch_size=32, train_split_ratio=0.8):
    train_dataset = SpeakerRecognitionDataset(root, split="train", augment=True)
    
    test_dataset = None
    test_dir = os.path.join(root, "test")
    if os.path.exists(test_dir):
        test_dataset = SpeakerRecognitionDataset(root, split="test", augment=False)
    
    if test_dataset is None or len(test_dataset.audio_files) == 0:
        print("No test folder found, splitting train data...")
        indices = list(range(len(train_dataset.audio_files)))
        np.random.seed(42)
        np.random.shuffle(indices)
        
        split_idx = int(len(indices) * train_split_ratio)
        train_indices = indices[:split_idx]
        val_indices = indices[split_idx:]
        
        train_dataset.audio_files = [train_dataset.audio_files[i] for i in train_indices]
        train_dataset.labels = [train_dataset.labels[i] for i in train_indices]
        
        test_dataset = SpeakerRecognitionDataset(root, split="train", augment=False)
        test_dataset.audio_files = [test_dataset.audio_files[i] for i in val_indices]
        test_dataset.labels = [test_dataset.labels[i] for i in val_indices]
    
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
    
    print(f"Train samples: {len(train_dataset)}, Test samples: {len(test_dataset)}")
    return train_loader, test_loader, train_dataset.num_classes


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


def save_training_plot(history, model_name, output_dir="plots"):
    os.makedirs(output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = [h["epoch"] for h in history]
    train_accs = [h["train_acc"] for h in history]
    test_accs = [h["test_acc"] for h in history]
    
    axes[0].plot(epochs, train_accs, color="#2196F3", label="Train", linewidth=2, linestyle="--")
    axes[0].plot(epochs, test_accs, color="#F44336", label="Test", linewidth=2)
    
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title(f"Training Curves - {model_name}")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    best_acc = max(test_accs)
    axes[1].bar(["Best Accuracy"], [best_acc], color="#4CAF50", alpha=0.85, edgecolor="black")
    axes[1].text(0, best_acc + 1, f"{best_acc:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=14)
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title(f"Best Test Accuracy - {model_name}")
    axes[1].set_ylim(0, 100)
    axes[1].grid(True, axis="y", alpha=0.3)
    
    plt.tight_layout()
    plot_file = f"{output_dir}/speaker_{model_name.lower().replace(' ', '_')}_training.png"
    plt.savefig(plot_file, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Plot saved to {plot_file}")


def main():
    parser = argparse.ArgumentParser(description="HELIX Speaker Recognition Training")
    parser.add_argument("--data_root", type=str, required=True, help="Path to Speaker Recognition dataset")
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
        print(f"\nERROR: Dataset not found at '{args.data_root}'")
        print("\nExpected structure:")
        print("  data/")
        print("  ├── speaker1/")
        print("  │   ├── audio1.wav")
        print("  │   └── audio2.wav")
        print("  ├── speaker2/")
        print("  │   └── audio1.wav")
        print("  └── ...")
        return

    train_loader, test_loader, num_classes = get_dataloaders(args.data_root, batch_size=args.batch_size)
    
    print(f"Number of speakers (classes): {num_classes}")

    results = {}

    if args.model in ["pure_mamba", "all"]:
        print("\n" + "="*60)
        print("Training Pure Mamba (6 BiMamba layers)")
        print("="*60)

        model_pure_mamba = RawWaveformMamba(
            num_classes=num_classes,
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
        save_training_plot(history_pure_mamba, "Pure Mamba")

    if args.model in ["hybrid", "all"]:
        print("\n" + "="*60)
        print("Training Hybrid (5 BiMamba + Layer 4 = Attention)")
        print("="*60)

        model_hybrid = RawWaveformMamba(
            num_classes=num_classes,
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
        save_training_plot(history_hybrid, "Hybrid HELIX")

    if args.model in ["pure_attention", "all"]:
        print("\n" + "="*60)
        print("Training Pure Attention (6 attention layers)")
        print("="*60)

        model_pure_attention = RawWaveformMamba(
            num_classes=num_classes,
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
        save_training_plot(history_pure_attention, "Pure Attention")

    if args.model == "all":
        print("\n" + "="*60)
        print("FINAL RESULTS - Speaker Recognition")
        print("="*60)
        print(f"\n| Model              | Best Accuracy |")
        print(f"|--------------------|---------------|")
        print(f"| Pure Mamba         | {results['pure_mamba']['best_acc']:.1f}%        |")
        print(f"| Hybrid (HELIX)     | {results['hybrid']['best_acc']:.1f}%        |")
        print(f"| Pure Attention     | {results['pure_attention']['best_acc']:.1f}%        |")
        print("\n" + "="*60)

    os.makedirs("results", exist_ok=True)
    with open("results/speaker_recognition_results.json", "w") as f:
        json.dump({k: {"best_acc": v["best_acc"]} for k, v in results.items()}, f, indent=2)
    print("\nResults saved to results/speaker_recognition_results.json")


if __name__ == "__main__":
    main()
