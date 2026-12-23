
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "model"))

from configs.segformer_b2_busbra_aug import *
from segformer_b2 import SegFormerB2


def preprocess_image(image_path):
    image = Image.open(image_path).convert("RGB")
    original_size = image.size

    target_size = INPUT_SIZE
    original_w, original_h = original_size

    scale = min(
        target_size / original_w,
        target_size / original_h
    )

    new_w = round(original_w * scale)
    new_h = round(original_h * scale)

    resized = image.resize(
        (new_w, new_h),
        Image.Resampling.BILINEAR
    )

    left = (target_size - new_w) // 2
    top = (target_size - new_h) // 2

    canvas = Image.new(
        "RGB",
        (target_size, target_size),
        (0, 0, 0)
    )

    canvas.paste(resized, (left, top))

    array = np.asarray(canvas, dtype=np.float32) / 255.0

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    array = (array - mean) / std
    tensor = torch.from_numpy(
        array.transpose(2, 0, 1).copy()
    ).float().unsqueeze(0)

    geometry = {
        "left": left,
        "top": top,
        "new_w": new_w,
        "new_h": new_h,
        "original_size": original_size
    }

    return image, tensor, geometry


def restore_original_size(prediction, geometry):
    left = geometry["left"]
    top = geometry["top"]
    new_w = geometry["new_w"]
    new_h = geometry["new_h"]

    original_w, original_h = geometry["original_size"]

    # Remove the padding added during preprocessing.
    prediction = prediction[
        top:top + new_h,
        left:left + new_w
    ]

    # Restore the original image dimensions.
    mask = Image.fromarray(
        (prediction.astype(np.uint8) * 255)
    )

    mask = mask.resize(
        (original_w, original_h),
        Image.Resampling.NEAREST
    )

    return mask


def create_overlay(original_image, mask):
    image_array = np.asarray(
        original_image.convert("RGB")
    ).copy()

    mask_array = np.asarray(mask) > 0

    red = np.zeros_like(image_array)
    red[:, :, 0] = 255

    image_array[mask_array] = (
        0.55 * image_array[mask_array] +
        0.45 * red[mask_array]
    ).astype(np.uint8)

    return Image.fromarray(image_array)


def run_inference(image_path, fold, output_dir):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint_path = (
        PROJECT_ROOT /
        "checkpoints" /
        "augmented" /
        f"segformer_b2_fold{fold}_best.pth"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    model = SegFormerB2(num_classes=NUM_CLASSES).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.eval()

    original_image, image_tensor, geometry = preprocess_image(
        image_path
    )

    image_tensor = image_tensor.to(device)

    with torch.inference_mode():
        logits = model(image_tensor)
        prediction = logits.argmax(dim=1)[0].cpu().numpy()

    mask = restore_original_size(prediction, geometry)
    overlay = create_overlay(original_image, mask)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_name = Path(image_path).stem

    mask_path = output_dir / f"{image_name}_mask.png"
    overlay_path = output_dir / f"{image_name}_overlay.png"

    mask.save(mask_path)
    overlay.save(overlay_path)

    print("Inference completed successfully.")
    print("Device:", device)
    print("Checkpoint:", checkpoint_path)
    print("Original image size:", original_image.size)
    print("Predicted lesion pixels:", int(prediction.sum()))
    print("Mask saved:", mask_path)
    print("Overlay saved:", overlay_path)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="SegFormer-B2 BUS-BRA lesion segmentation"
    )

    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to input ultrasound image"
    )

    parser.add_argument(
        "--fold",
        type=int,
        choices=[1, 2, 3, 4, 5],
        default=1,
        help="Trained fold checkpoint to use"
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(PROJECT_ROOT / "results" / "inference"),
        help="Directory for predicted mask and overlay"
    )

    args = parser.parse_args()

    run_inference(
        args.image,
        args.fold,
        args.output_dir
    )
