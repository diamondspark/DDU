"""
Training loops for MLP and MoLFormer docking models.

Both ``train_mlp_model`` and ``train_molformer_model``:
  - Use the loss function specified in ``config.global_params.loss``
    (``'crossentropy'`` or ``'focal'``).
  - Apply cosine-annealing LR schedule (MoLFormer) or step-LR (MLP).
  - Include early stopping controlled by ``config.model_hps.patience``.
  - Return the best model (by validation loss), best val loss, val metrics,
    predicted probabilities, and true validation labels.
"""
from __future__ import annotations

import copy
import os
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from vinaAL.config.schema import ExperimentConfig
from vinaAL.metrics import log_metrics
from vinaAL.training.losses import FocalLoss


def _build_criterion(config: ExperimentConfig) -> nn.Module:
    loss_name = config.global_params.loss
    if loss_name == "crossentropy":
        print("Using CrossEntropy Loss")
        return nn.CrossEntropyLoss()
    if loss_name == "focal":
        print("Using Focal Loss")
        return FocalLoss(alpha=0.25, gamma=2.0, reduction="mean")
    raise ValueError(f"Unsupported loss type: '{loss_name}'")


# ---------------------------------------------------------------------------
# MLP trainer
# ---------------------------------------------------------------------------

def train_mlp_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    al_iteration: int,
    config: ExperimentConfig,
    model_save_path: str,
    num_epochs: int | None = None,
    lr: float | None = None,
    weight_decay: float = 0.01,
    patience: int | None = None,
) -> tuple[nn.Module, float, dict, list, list]:
    """Train an MLP docking model with early stopping.

    Args:
        model: MLP model to train.
        train_loader: DataLoader for training data (features, labels).
        val_loader: DataLoader for validation data.
        al_iteration: Current AL iteration index (used in metric logging).
        config: Experiment configuration.
        model_save_path: Directory where the best checkpoint is written.
        num_epochs: Override config value if provided.
        lr: Override config value if provided.
        weight_decay: L2 regularisation coefficient.
        patience: Override config value if provided.

    Returns:
        ``(model, best_val_loss, val_metrics, val_proba, val_labels)``
    """
    n_epochs = num_epochs or config.model_hps.n_epochs
    lr = lr or config.model_hps.lr
    pat = patience or config.model_hps.patience

    device = next(model.parameters()).device
    criterion = _build_criterion(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=40, gamma=0.1)

    best_val_loss = float("inf")
    best_epoch = -1
    early_stop_counter = 0
    best_state: Any = None
    final_val_proba: list = []
    final_val_labels: list = []

    for epoch in range(n_epochs):
        model.train()
        total_loss = 0.0
        for feats, labels in tqdm(train_loader, desc=f"[MLP] Epoch {epoch+1}/{n_epochs}"):
            feats, labels = feats.to(device), labels.long().to(device)
            noise = torch.normal(0, 0.01, size=feats.size(), device=device)
            optimizer.zero_grad()
            loss = criterion(model(feats + noise), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()
        print(f"  Train loss: {total_loss / len(train_loader):.4f}")

        # Validation
        model.eval()
        val_loss = 0.0
        val_proba, val_labels, pred_labels = [], [], []
        with torch.no_grad():
            for feats, labels in val_loader:
                feats, labels = feats.to(device), labels.long().to(device)
                out = model(feats)
                val_loss += criterion(out, labels).item()
                prob = torch.softmax(out, dim=1)[:, 1].cpu().numpy()
                preds = out.argmax(dim=1).cpu().numpy()
                val_proba.extend(prob)
                val_labels.extend(labels.cpu().numpy())
                pred_labels.extend(preds)

        avg_val_loss = val_loss / len(val_loader)
        print(f"  Val loss: {avg_val_loss:.4f}")
        log_metrics(val_labels, pred_labels, al_iteration)
        final_val_proba, final_val_labels = val_proba, val_labels

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch
            early_stop_counter = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            early_stop_counter += 1
        if early_stop_counter >= pat:
            print(f"  Early stopping at epoch {epoch+1} (best: {best_epoch+1})")
            break
        torch.cuda.empty_cache()

    model.load_state_dict(best_state)
    val_metrics = log_metrics(final_val_labels, [int(p > 0.5) for p in final_val_proba], al_iteration)
    os.makedirs(model_save_path, exist_ok=True)
    return model, best_val_loss, val_metrics, final_val_proba, final_val_labels


# ---------------------------------------------------------------------------
# MoLFormer trainer
# ---------------------------------------------------------------------------

def train_molformer_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: ExperimentConfig,
    model_save_path: str,
    num_epochs: int | None = None,
    lr: float | None = None,
    weight_decay: float = 0.01,
    patience: int | None = None,
) -> tuple[nn.Module, float, dict, list, list]:
    """Train a MoLFormer model with cosine LR annealing and early stopping.

    Args:
        model: MoLFormer variant to train.
        train_loader: DataLoader yielding dicts with ``input_ids``,
            ``attention_mask``, and ``labels``.
        val_loader: DataLoader for validation data.
        config: Experiment configuration.
        model_save_path: Directory where the best checkpoint is written.
        num_epochs: Override config value if provided.
        lr: Override config value if provided.
        weight_decay: L2 regularisation coefficient.
        patience: Override config value if provided.

    Returns:
        ``(model, best_val_loss, val_metrics, val_proba, val_labels)``
    """
    n_epochs = num_epochs or config.model_hps.n_epochs
    lr = lr or config.model_hps.lr
    pat = patience or config.model_hps.patience

    device = next(model.parameters()).device
    os.makedirs(model_save_path, exist_ok=True)

    criterion = _build_criterion(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15, eta_min=1e-8)

    best_val_loss = float("inf")
    best_epoch = -1
    early_stop_counter = 0
    best_state: Any = None
    final_val_proba: list = []
    final_val_labels: list = []
    final_pred_labels: list = []

    for epoch in range(n_epochs):
        model.train()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f"[MoLFormer] Epoch {epoch+1}/{n_epochs}"):
            optimizer.zero_grad()
            out = model(
                batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            loss = criterion(out, batch["labels"].to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"  Train loss: {total_loss / len(train_loader):.4f}")

        # Validation
        model.eval()
        val_losses, val_proba, val_labels, pred_labels = [], [], [], []
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"  Validation {epoch+1}/{n_epochs}"):
                out = model(
                    batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                )
                labels = batch["labels"].to(device)
                val_losses.append(criterion(out, labels).item())
                prob = torch.softmax(out, dim=1)[:, 1].cpu().numpy()
                preds = out.argmax(dim=1).cpu().numpy()
                val_proba.extend(prob)
                pred_labels.extend(preds)
                val_labels.extend(labels.cpu().numpy())

        avg_val_loss = sum(val_losses) / len(val_losses)
        scheduler.step(avg_val_loss)
        print(f"  Val loss: {avg_val_loss:.4f}")
        final_val_proba, final_val_labels, final_pred_labels = val_proba, val_labels, pred_labels

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch
            early_stop_counter = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            early_stop_counter += 1
        if early_stop_counter >= pat:
            print(f"  Early stopping at epoch {epoch+1} (best: {best_epoch+1})")
            break
        torch.cuda.empty_cache()

    model.load_state_dict(best_state)
    val_metrics = log_metrics(final_val_labels, final_pred_labels, 0)
    return model, best_val_loss, val_metrics, final_val_proba, final_val_labels
