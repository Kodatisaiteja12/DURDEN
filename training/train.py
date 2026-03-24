import sys
import os

# Add project root to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model.transformer import DavinciLLM
from model.config import ModelConfig
from training.dataset import TextDataset
from utils.checkpoint import save_checkpoint, load_checkpoint
from collections import Counter

# --------------------------------------------------
# Device
# --------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

# --------------------------------------------------
# Paths
# --------------------------------------------------
CHECKPOINT_DIR = "model/weights"
LAST_CKPT = os.path.join(CHECKPOINT_DIR, "model_last.pt")
BEST_CKPT = os.path.join(CHECKPOINT_DIR, "model_best.pt")

# --------------------------------------------------
# Dataset
# --------------------------------------------------
dataset = TextDataset(
    text_file="data/processed/assistant_train.txt",
    tokenizer_path="tokenizer/davinci_tokenizer.model",
    seq_len=16  # small because dataset is small
)

loader = DataLoader(dataset, batch_size=16, shuffle=True)

# --------------------------------------------------
# Model, Optimizer, Loss
# --------------------------------------------------
model = DavinciLLM().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
loss_fn = nn.CrossEntropyLoss()

# --------------------------------------------------
# Config (SAFE for pickling)
# --------------------------------------------------
CONFIG_DICT = {
    "vocab_size": ModelConfig.vocab_size,
    "max_seq_len": ModelConfig.max_seq_len,
    "n_layers": ModelConfig.n_layers,
    "n_heads": ModelConfig.n_heads,
    "d_model": ModelConfig.d_model,
    "d_ff": ModelConfig.d_ff,
    "dropout": ModelConfig.dropout,
}

# --------------------------------------------------
# Resume logic (SAFE)
# --------------------------------------------------
start_epoch = 0
best_loss = float("inf")

ckpt = None
if os.path.exists(LAST_CKPT):
    ckpt = load_checkpoint(LAST_CKPT, model, optimizer, device="cpu")

if ckpt is not None:
    start_epoch = ckpt["epoch"] + 1
    best_loss = ckpt["loss"]
    model.to(device)
    print(f"Resumed from epoch {start_epoch} | Best loss: {best_loss:.4f}")
else:
    print("No valid checkpoint found. Training from scratch.")

# --------------------------------------------------
# Training Loop
# --------------------------------------------------
EPOCHS = 10

for epoch in range(start_epoch, EPOCHS):
    model.train()
    total_loss = 0.0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        logits = model(x)
        loss = loss_fn(
            logits.view(-1, logits.size(-1)),
            y.view(-1)
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(loader)
    print(f"Epoch {epoch + 1}/{EPOCHS} | Loss: {avg_loss:.4f}")

    # --------------------------------------------------
    # Save LAST checkpoint
    # --------------------------------------------------
    save_checkpoint(
        LAST_CKPT,
        model,
        optimizer,
        epoch,
        avg_loss,
        config=CONFIG_DICT,
    )

    # --------------------------------------------------
    # Save per-epoch checkpoint
    # --------------------------------------------------
    save_checkpoint(
        os.path.join(CHECKPOINT_DIR, f"model_epoch_{epoch + 1}.pt"),
        model,
        optimizer,
        epoch,
        avg_loss,
        config=CONFIG_DICT,
    )

    # --------------------------------------------------
    # Save BEST checkpoint
    # --------------------------------------------------
    if avg_loss < best_loss:
        best_loss = avg_loss
        save_checkpoint(
            BEST_CKPT,
            model,
            optimizer,
            epoch,
            avg_loss,
            config=CONFIG_DICT,
        )
        print("New best model saved.")
