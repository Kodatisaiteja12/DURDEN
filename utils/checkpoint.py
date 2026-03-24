import os
import torch

def save_checkpoint(
    path,
    model,
    optimizer,
    epoch,
    loss,
    config,
):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "loss": loss,
        "config": dict(config),  # ✅ FIX HERE
    }

    torch.save(checkpoint, path)



def load_checkpoint(path, model, optimizer=None, device="cpu"):
    try:
        checkpoint = torch.load(path, map_location=device)
    except Exception as e:
        print(f"Failed to load checkpoint ({e}). Starting fresh.")
        return None

    model.load_state_dict(checkpoint["model_state"])

    if optimizer is not None and "optimizer_state" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state"])

    return checkpoint
