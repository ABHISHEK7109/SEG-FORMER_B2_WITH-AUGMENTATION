import torch
from tqdm.auto import tqdm


def train_one_epoch(model, loader, optimizer, criterion, scaler, device):
    model.train()
    total_loss = 0.0

    progress = tqdm(loader, desc="Training", leave=False)

    for images, masks in progress:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type="cuda", dtype=torch.float16):
            outputs = model(images)
            loss = criterion(outputs, masks)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        progress.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / len(loader)


def validate_one_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_intersection = 0
    total_union = 0
    total_pred = 0
    total_target = 0

    with torch.no_grad():
        progress = tqdm(loader, desc="Validation", leave=False)

        for images, masks in progress:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            with torch.autocast(device_type="cuda", dtype=torch.float16):
                outputs = model(images)
                loss = criterion(outputs, masks)

            predictions = outputs.argmax(dim=1)

            pred = predictions == 1
            target = masks == 1

            total_intersection += (pred & target).sum().item()
            total_union += (pred | target).sum().item()
            total_pred += pred.sum().item()
            total_target += target.sum().item()
            total_loss += loss.item()

    dice = (2 * total_intersection) / (
        total_pred + total_target + 1e-7
    )
    iou = total_intersection / (total_union + 1e-7)

    return total_loss / len(loader), dice, iou
