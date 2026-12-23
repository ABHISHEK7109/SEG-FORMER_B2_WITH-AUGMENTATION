import os
import sys
import argparse
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "src"), os.path.join(ROOT, "model")]

from configs.segformer_b2_busbra_aug import *
from segformer_b2 import SegFormerB2
from dataset import BUSBRADataset
from pretrained import load_pretrained_encoder
from engine import train_one_epoch, validate_one_epoch
from splits import create_fold_split


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main(fold, resume=None):
    seed_everything(RANDOM_SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    print("Experiment: SegFormer-B2 with augmentation")
    print("Checkpoint directory:", CHECKPOINT_DIR)

    metadata = pd.read_csv(METADATA_CSV)
    fold_data = pd.read_csv(FOLD_CSV)

    train_df, val_df, _ = create_fold_split(
        metadata, fold_data, fold, VALIDATION_RATIO, RANDOM_SEED
    )

    print("Training samples:", len(train_df))
    print("Validation samples:", len(val_df))

    # Augmentation enabled ONLY for training.
    train_loader = DataLoader(
        BUSBRADataset(
            train_df, str(IMAGE_DIR), str(MASK_DIR), augment=True
        ),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda")
    )

    # Validation remains identical to the baseline.
    val_loader = DataLoader(
        BUSBRADataset(
            val_df, str(IMAGE_DIR), str(MASK_DIR), augment=False
        ),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda")
    )

    model = SegFormerB2(num_classes=NUM_CLASSES)

    if resume is None:
        load_pretrained_encoder(model, str(PRETRAINED_CHECKPOINT))

    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scaler = torch.amp.GradScaler(
        "cuda", enabled=(device.type == "cuda" and USE_AMP)
    )

    start_epoch = 1
    best_dice = -1.0

    if resume:
        state = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer_state_dict"])

        if "scaler_state_dict" in state:
            scaler.load_state_dict(state["scaler_state_dict"])

        start_epoch = state["epoch"] + 1
        best_dice = state["val_dice"]

        best_path = CHECKPOINT_DIR / f"segformer_b2_fold{fold}_best.pth"
        if best_path.exists():
            best_state = torch.load(
                best_path, map_location="cpu", weights_only=False
            )
            best_dice = best_state["val_dice"]

        print("Resuming from epoch:", state["epoch"])
        print("Previous best validation Dice:", best_dice)
    else:
        print("Starting fresh from pretrained MiT-B2 weights.")

    history = []

    for epoch in range(start_epoch, EPOCHS + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, scaler, device
        )

        val_loss, val_dice, val_iou = validate_one_epoch(
            model, val_loader, criterion, device
        )

        print(
            f"Fold {fold} | Epoch {epoch}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Dice: {val_dice:.4f} | Val IoU: {val_iou:.4f}"
        )

        history.append({
            "fold": fold,
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_dice": val_dice,
            "val_iou": val_iou
        })

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_dice": val_dice,
            "val_iou": val_iou
        }

        last_path = CHECKPOINT_DIR / f"segformer_b2_fold{fold}_last.pth"
        torch.save(checkpoint, last_path)

        if val_dice > best_dice:
            best_dice = val_dice
            best_path = CHECKPOINT_DIR / f"segformer_b2_fold{fold}_best.pth"
            torch.save(checkpoint, best_path)
            print("Saved new best augmented checkpoint.")

    history_path = RESULTS_DIR / f"fold{fold}_training_history.csv"
    pd.DataFrame(history).to_csv(history_path, index=False)

    print(f"Fold {fold} finished. Best Dice: {best_dice:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, choices=[1, 2, 3, 4, 5], required=True)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()
    main(args.fold, args.resume)
