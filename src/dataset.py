
import os
import numpy as np
import torch
import albumentations as A
from torch.utils.data import Dataset
from PIL import Image


class BUSBRADataset(Dataset):
    def __init__(self, dataframe, image_dir, mask_dir, augment=False):
        self.df = dataframe.reset_index(drop=True)
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.augment = augment

        self.mean = np.array(
            [0.485, 0.456, 0.406], dtype=np.float32
        )
        self.std = np.array(
            [0.229, 0.224, 0.225], dtype=np.float32
        )

        # Augmentation is applied only when explicitly enabled.
        self.transform = None

        if self.augment:
            self.transform = A.Compose([
                A.HorizontalFlip(p=0.5),

                A.Affine(
                    scale=(0.9, 1.1),
                    rotate=(-10, 10),
                    interpolation=1,       # Linear interpolation for image
                    mask_interpolation=0,  # Nearest-neighbour for mask
                    border_mode=0,         # Constant border
                    fill=0,
                    fill_mask=0,
                    p=0.7
                ),

                A.RandomBrightnessContrast(
                    brightness_limit=0.1,
                    contrast_limit=0.1,
                    p=0.5
                )
            ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_id = row["ID"]

        image_path = os.path.join(
            self.image_dir, image_id + ".png"
        )

        mask_id = image_id.replace("bus_", "mask_", 1)
        mask_path = os.path.join(
            self.mask_dir, mask_id + ".png"
        )

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        target_size = 512
        w, h = image.size

        scale = min(target_size / w, target_size / h)
        new_w = round(w * scale)
        new_h = round(h * scale)

        image = image.resize(
            (new_w, new_h), Image.Resampling.BILINEAR
        )
        mask = mask.resize(
            (new_w, new_h), Image.Resampling.NEAREST
        )

        left = (target_size - new_w) // 2
        top = (target_size - new_h) // 2

        image_canvas = Image.new(
            "RGB", (target_size, target_size), (0, 0, 0)
        )
        mask_canvas = Image.new(
            "L", (target_size, target_size), 0
        )

        image_canvas.paste(image, (left, top))
        mask_canvas.paste(mask, (left, top))

        # Convert to NumPy arrays before augmentation.
        image_array = np.asarray(image_canvas, dtype=np.uint8).copy()
        mask_array = np.asarray(mask_canvas, dtype=np.uint8).copy()

        # Apply identical geometric transformations to image and mask.
        if self.transform is not None:
            transformed = self.transform(
                image=image_array,
                mask=mask_array
            )
            image_array = transformed["image"]
            mask_array = transformed["mask"]

        # Original normalization is preserved.
        image_array = image_array.astype(np.float32) / 255.0
        image_array = (image_array - self.mean) / self.std

        # Binary segmentation: background=0, lesion=1.
        mask_array = (mask_array > 0).astype(np.int64)

        image_tensor = torch.from_numpy(
            image_array.transpose(2, 0, 1).copy()
        ).float()

        mask_tensor = torch.from_numpy(
            mask_array.copy()
        ).long()

        return image_tensor, mask_tensor
