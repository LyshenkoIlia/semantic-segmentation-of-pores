"""Train a small U-Net on generated clean/noisy pore images."""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split


class PoreDataset(Dataset):
    def __init__(self, clean_dir, noisy_dir, size=256, augment=True):
        clean_dir, noisy_dir = Path(clean_dir), Path(noisy_dir)
        noisy_files = sorted(noisy_dir.glob("*_noisy.png"))
        self.samples = []
        for noisy_path in noisy_files:
            clean_path = clean_dir / noisy_path.name.replace("_noisy.png", "_clean.png")
            if clean_path.exists():
                self.samples.append((noisy_path, clean_path))
        if not self.samples:
            raise RuntimeError(f"No paired images found in {noisy_dir} and {clean_dir}")
        self.size = size
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        noisy_path, clean_path = self.samples[idx]
        noisy = cv2.imread(str(noisy_path), cv2.IMREAD_GRAYSCALE)
        clean = cv2.imread(str(clean_path), cv2.IMREAD_GRAYSCALE)
        if noisy is None or clean is None:
            raise RuntimeError(f"Failed to read pair: {noisy_path}")
        if noisy.shape != clean.shape:
            raise ValueError(f"Shape mismatch: {noisy_path}")

        if self.size and noisy.shape[0] != self.size:
            noisy = cv2.resize(noisy, (self.size, self.size), interpolation=cv2.INTER_AREA)
            clean = cv2.resize(clean, (self.size, self.size), interpolation=cv2.INTER_NEAREST)

        if self.augment:
            if random.random() < 0.5:
                noisy = np.flip(noisy, axis=1).copy()
                clean = np.flip(clean, axis=1).copy()
            if random.random() < 0.5:
                noisy = np.flip(noisy, axis=0).copy()
                clean = np.flip(clean, axis=0).copy()
            k = random.randint(0, 3)
            if k:
                noisy = np.rot90(noisy, k).copy()
                clean = np.rot90(clean, k).copy()

        # pores are black (0) in clean masks
        mask = (clean < 127).astype(np.float32)
        image = noisy.astype(np.float32) / 255.0
        image = torch.from_numpy(image).unsqueeze(0)
        mask = torch.from_numpy(mask).unsqueeze(0)
        return image, mask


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


@torch.no_grad()
def evaluate(model, loader, device, threshold=0.5):
    model.eval()
    bce = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    n = 0
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        logits = model(images)
        loss = bce(logits, masks) + dice_loss(logits, masks)
        probs = torch.sigmoid(logits)
        preds = (probs > threshold).float()
        inter = (preds * masks).sum(dim=(1, 2, 3))
        union = (preds + masks - preds * masks).sum(dim=(1, 2, 3))
        dice = (2 * inter + 1e-6) / (preds.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3)) + 1e-6)
        iou = (inter + 1e-6) / (union + 1e-6)
        bs = images.size(0)
        total_loss += loss.item() * bs
        total_dice += dice.sum().item()
        total_iou += iou.sum().item()
        n += bs
    return {"loss": total_loss / n, "dice": total_dice / n, "iou": total_iou / n}


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = PoreDataset(args.clean_dir, args.noisy_dir, size=args.size, augment=True)
    val_size = max(1, int(len(dataset) * args.val_split))
    train_size = len(dataset) - val_size
    generator = torch.Generator().manual_seed(args.seed)
    train_ds, val_ds = random_split(dataset, [train_size, val_size], generator=generator)
    # disable augmentation for validation
    val_ds.dataset = PoreDataset(args.clean_dir, args.noisy_dir, size=args.size, augment=False)
    # keep same indices by rebuilding subset
    val_indices = val_ds.indices
    val_ds = torch.utils.data.Subset(val_ds.dataset, val_indices)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = UNet(base=args.base).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    bce = nn.BCEWithLogitsLoss()

    best_dice = -1.0
    history = []
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "unet_pores.pt"

    print(f"Device: {device}")
    print(f"Samples: total={len(dataset)} train={train_size} val={val_size} size={args.size}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        seen = 0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = bce(logits, masks) + dice_loss(logits, masks)
            loss.backward()
            optimizer.step()
            running += loss.item() * images.size(0)
            seen += images.size(0)
        train_loss = running / seen
        val_metrics = evaluate(model, val_loader, device)
        scheduler.step(val_metrics["loss"])
        history.append({"epoch": epoch, "train_loss": train_loss, **{f"val_{k}": v for k, v in val_metrics.items()}})
        print(f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_loss:.4f} | val_loss={val_metrics['loss']:.4f} | val_dice={val_metrics['dice']:.4f} | val_iou={val_metrics['iou']:.4f}")
        if val_metrics["dice"] > best_dice:
            best_dice = val_metrics["dice"]
            torch.save({"model_state": model.state_dict(), "config": vars(args), "best_dice": best_dice}, model_path)

    # final eval on best model
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    best_metrics = evaluate(model, val_loader, device)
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
    parser.add_argument("--out-dir", default="output/unet")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
