import os
import sys
import argparse
import pandas as pd
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "model"))

from configs.segformer_b2_busbra_aug import *
from segformer_b2 import SegFormerB2
from dataset import BUSBRADataset
from splits import create_fold_split
from metrics import calculate_binary_metrics


def main(fold):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    metadata = pd.read_csv(METADATA_CSV)
    fold_data = pd.read_csv(FOLD_CSV)

    _, _, test_df = create_fold_split(
        metadata, fold_data, fold, VALIDATION_RATIO, RANDOM_SEED
    )

    # Test data is NEVER augmented.
    test_dataset = BUSBRADataset(
        test_df, str(IMAGE_DIR), str(MASK_DIR), augment=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda")
    )

    model = SegFormerB2(num_classes=NUM_CLASSES).to(device)

    checkpoint_path = CHECKPOINT_DIR / f"segformer_b2_fold{fold}_best.pth"

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Augmented checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    image_metrics = []

    with torch.no_grad():
        for images, masks in test_loader:
            images = images.to(device)
            masks = masks.to(device)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(device.type == "cuda" and USE_AMP)
            ):
                outputs = model(images)

            predictions = outputs.argmax(dim=1)

            for prediction, target in zip(predictions, masks):
                image_metrics.append(
                    calculate_binary_metrics(prediction, target)
                )

    results = pd.DataFrame(image_metrics)

    intersection = results["intersection"].sum()
    union = results["union"].sum()
    pred_count = results["pred_count"].sum()
    target_count = results["target_count"].sum()

    global_dice = 2 * intersection / (pred_count + target_count + 1e-7)
    global_iou = intersection / (union + 1e-7)
    mean_dice = results["Dice"].mean()
    mean_iou = results["IoU"].mean()

    print(f"Fold {fold} test images: {len(results)}")
    print(f"Global Dice: {global_dice:.4f}")
    print(f"Global IoU: {global_iou:.4f}")
    print(f"Mean image Dice: {mean_dice:.4f}")
    print(f"Mean image IoU: {mean_iou:.4f}")

    results_path = RESULTS_DIR / f"fold{fold}_test_metrics.csv"
    results.to_csv(results_path, index=False)

    summary = pd.DataFrame([{
        "fold": fold,
        "test_images": len(results),
        "global_dice": global_dice,
        "global_iou": global_iou,
        "mean_image_dice": mean_dice,
        "mean_image_iou": mean_iou
    }])

    summary.to_csv(
        RESULTS_DIR / f"fold{fold}_test_summary.csv",
        index=False
    )

    print("Saved augmented test results:", results_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, choices=[1, 2, 3, 4, 5], required=True)
    args = parser.parse_args()
    main(args.fold)
