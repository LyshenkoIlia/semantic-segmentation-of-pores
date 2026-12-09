"""Train a small U-Net on generated clean/noisy pore images."""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split


class PoreDataset(Dataset):
    def __init__(self, clean_dir, noisy_dir, attention_dir=None, size=256, augment=True):
        clean_dir, noisy_dir = Path(clean_dir), Path(noisy_dir)
        self.attention_dir = Path(attention_dir) if attention_dir else None
        noisy_files = sorted(noisy_dir.glob("*_noisy.png"))
        self.samples = []
        missing_attention = 0
        for noisy_path in noisy_files:
            clean_path = clean_dir / noisy_path.name.replace("_noisy.png", "_clean.png")
            if not clean_path.exists():
                continue
            attention_path = None
            if self.attention_dir:
                attention_path = self.attention_dir / noisy_path.name.replace("_noisy.png", "_attention.png")
                if not attention_path.exists():
                    attention_path = None
                    missing_attention += 1
            self.samples.append((noisy_path, clean_path, attention_path))
        if not self.samples:
            raise RuntimeError(f"No paired images found in {noisy_dir} and {clean_dir}")
        if self.attention_dir and missing_attention:
            print(f"Warning: {missing_attention} samples have no attention map, using zeros.")
        self.size = size
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        noisy_path, clean_path, attention_path = self.samples[idx]
        noisy = cv2.imread(str(noisy_path), cv2.IMREAD_GRAYSCALE)
        clean = cv2.imread(str(clean_path), cv2.IMREAD_GRAYSCALE)
        if noisy is None or clean is None:
            raise RuntimeError(f"Failed to read pair: {noisy_path}")
        if noisy.shape != clean.shape:
            raise ValueError(f"Shape mismatch: {noisy_path}")
        if attention_path is not None:
            attention = cv2.imread(str(attention_path), cv2.IMREAD_GRAYSCALE)
            if attention is None:
                raise RuntimeError(f"Failed to read attention map: {attention_path}")
            if attention.shape != clean.shape:
                raise ValueError(f"Attention shape mismatch: {attention_path}")
        else:
            attention = np.zeros_like(clean)

        if self.size and noisy.shape[0] != self.size:
            noisy = cv2.resize(noisy, (self.size, self.size), interpolation=cv2.INTER_AREA)
            clean = cv2.resize(clean, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
            attention = cv2.resize(attention, (self.size, self.size), interpolation=cv2.INTER_NEAREST)

        if self.augment:
            if random.random() < 0.5:
                noisy = np.flip(noisy, axis=1).copy()
                clean = np.flip(clean, axis=1).copy()
                attention = np.flip(attention, axis=1).copy()
            if random.random() < 0.5:
                noisy = np.flip(noisy, axis=0).copy()
                clean = np.flip(clean, axis=0).copy()
                attention = np.flip(attention, axis=0).copy()
            k = random.randint(0, 3)
            if k:
                noisy = np.rot90(noisy, k).copy()
                clean = np.rot90(clean, k).copy()
                attention = np.rot90(attention, k).copy()

        # pores are black (0) in clean masks
        mask = (clean < 127).astype(np.float32)
        attention = (attention > 127).astype(np.float32)
        image = noisy.astype(np.float32) / 255.0
        image = torch.from_numpy(image).unsqueeze(0)
        mask = torch.from_numpy(mask).unsqueeze(0)
        attention = torch.from_numpy(attention).unsqueeze(0)
        return image, mask, attention


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, base=32):
        super().__init__()
        self.enc1 = ConvBlock(in_ch, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.enc4 = ConvBlock(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = ConvBlock(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = ConvBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = ConvBlock(base * 2, base)
        self.out = nn.Conv2d(base, out_ch, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(e4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out(d1)


def dice_loss(logits, target, eps=1e-6):
    probs = torch.sigmoid(logits)
    num = 2 * (probs * target).sum(dim=(1, 2, 3))
    den = (probs + target).sum(dim=(1, 2, 3)) + eps
    return 1 - (num / den).mean()


def weighted_bce_with_logits(logits, target, attention, attention_weight):
    bce_raw = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    if attention_weight <= 0:
        return bce_raw.mean()
    weight = 1.0 + attention_weight * attention
    return (bce_raw * weight).sum() / weight.sum().clamp_min(1.0)


@torch.no_grad()
def evaluate(model, loader, device, attention_weight=0.0, threshold=0.5):
    model.eval()
    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    total_att_dice = 0.0
    att_batches = 0
    n = 0
    for images, masks, attention in loader:
        images, masks, attention = images.to(device), masks.to(device), attention.to(device)
        logits = model(images)
        bce = weighted_bce_with_logits(logits, masks, attention, attention_weight)
        loss = bce + dice_loss(logits, masks)
        probs = torch.sigmoid(logits)
        preds = (probs > threshold).float()
        inter = (preds * masks).sum(dim=(1, 2, 3))
        union = (preds + masks - preds * masks).sum(dim=(1, 2, 3))
        dice = (2 * inter + 1e-6) / (preds.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3)) + 1e-6)
        iou = (inter + 1e-6) / (union + 1e-6)

        # Attention-zone metric: how well model predicts gap pixels as background (0).
        # attention==1 marks separation pixels that should NOT be pore.
        att = attention
        if att.sum() > 0:
            pred_bg = (1.0 - preds) * att
            gt_bg = (1.0 - masks) * att
            att_dice = (2 * (pred_bg * gt_bg).sum() + 1e-6) / (pred_bg.sum() + gt_bg.sum() + 1e-6)
            total_att_dice += att_dice.item()
            att_batches += 1

        bs = images.size(0)
        total_loss += loss.item() * bs
        total_dice += dice.sum().item()
        total_iou += iou.sum().item()
        n += bs
    metrics = {"loss": total_loss / n, "dice": total_dice / n, "iou": total_iou / n}
    if att_batches:
        metrics["attention_bg_dice"] = total_att_dice / att_batches
    return metrics


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = PoreDataset(args.clean_dir, args.noisy_dir, attention_dir=args.attention_dir, size=args.size, augment=True)
    val_size = max(1, int(len(dataset) * args.val_split))
    train_size = len(dataset) - val_size
    generator = torch.Generator().manual_seed(args.seed)
    train_ds, val_ds = random_split(dataset, [train_size, val_size], generator=generator)
    # disable augmentation for validation
    val_ds.dataset = PoreDataset(args.clean_dir, args.noisy_dir, attention_dir=args.attention_dir, size=args.size, augment=False)
    # keep same indices by rebuilding subset
    val_indices = val_ds.indices
    val_ds = torch.utils.data.Subset(val_ds.dataset, val_indices)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = UNet(base=args.base).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    best_dice = -1.0
    history = []
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "unet_pores.pt"

    print(f"Device: {device}")
    print(f"Samples: total={len(dataset)} train={train_size} val={val_size} size={args.size}")
    print(f"Attention: dir={args.attention_dir} weight={args.attention_weight}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        seen = 0
        for images, masks, attention in train_loader:
            images, masks, attention = images.to(device), masks.to(device), attention.to(device)
            optimizer.zero_grad()
            logits = model(images)
            bce = weighted_bce_with_logits(logits, masks, attention, args.attention_weight)
            loss = bce + dice_loss(logits, masks)
            loss.backward()
            optimizer.step()
            running += loss.item() * images.size(0)
            seen += images.size(0)
        train_loss = running / seen
        val_metrics = evaluate(model, val_loader, device, attention_weight=args.attention_weight)
        scheduler.step(val_metrics["loss"])
        history.append({"epoch": epoch, "train_loss": train_loss, **{f"val_{k}": v for k, v in val_metrics.items()}})
        extra = f" | val_att_bg_dice={val_metrics['attention_bg_dice']:.4f}" if "attention_bg_dice" in val_metrics else ""
        print(f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_loss:.4f} | val_loss={val_metrics['loss']:.4f} | val_dice={val_metrics['dice']:.4f} | val_iou={val_metrics['iou']:.4f}{extra}")
        if val_metrics["dice"] > best_dice:
            best_dice = val_metrics["dice"]
            torch.save({"model_state": model.state_dict(), "config": vars(args), "best_dice": best_dice}, model_path)

    # final eval on best model
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    best_metrics = evaluate(model, val_loader, device, attention_weight=args.attention_weight)
    report = {
        "device": str(device),
        "total_samples": len(dataset),
        "train_samples": train_size,
        "val_samples": val_size,
        "best_val_metrics": best_metrics,
        "history": history,
        "model_path": str(model_path),
    }
    report_path = out_dir / "training_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Best model: {model_path}")
    print(f"Best val metrics: {best_metrics}")
    print(f"Report: {report_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean-dir", default="output/clean_background")
    parser.add_argument("--noisy-dir", default="output/noisy_background")
    parser.add_argument("--attention-dir", default="output/attention")
    parser.add_argument("--out-dir", default="output/unet")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--attention-weight", type=float, default=10.0,
                        help="Extra BCE weight for attention pixels (0 disables weighting)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
