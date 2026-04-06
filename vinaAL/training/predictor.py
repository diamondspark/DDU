"""
Inference functions for MLP and MoLFormer models.

Both ``predict_with_mlp`` and ``predict_with_molformer`` return a tuple of:
  (predicted_labels, predicted_proba, acquisition_scores)

The acquisition_scores array is what gets used by the AL loop to rank
molecules for selection; its semantics depend on the chosen acquisition
function (see ``vinaAL.active_learning.acquisition``).
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from vinaAL.active_learning.acquisition import AcquisitionFunction, AcqFnName


def predict_with_mlp(
    model: torch.nn.Module,
    dataloader: DataLoader,
    acquisition_function: AcqFnName = "greedy",
    n_mc_iter: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference on an MLP model (fingerprint-based).

    Args:
        model: Trained MLP model (DockingModel3K / DockingModel6K / DockingModelTx).
        dataloader: DataLoader yielding ``(features, dummy_labels)`` tuples.
        acquisition_function: Which acquisition scoring to apply.
        n_mc_iter: Number of MC-Dropout passes for uncertainty-based functions.

    Returns:
        ``(predicted_labels, predicted_proba, scores)`` — all 1-D numpy arrays
        of length equal to the dataset size.
    """
    device = next(model.parameters()).device
    model.eval()

    acq_fn = AcquisitionFunction(acquisition_function)
    needs_mc = acquisition_function in {"ucb", "unc", "bald"}

    all_labels: list = []
    all_proba: list = []
    all_scores: list = []

    with torch.no_grad():
        for batch_features, _ in tqdm(dataloader, desc="MLP Predict"):
            batch_features = batch_features.to(device)

            if needs_mc:
                mc_preds = []
                for _ in range(n_mc_iter):
                    model.train()
                    logits = model(batch_features)
                    mc_preds.append(torch.softmax(logits, dim=1).cpu().numpy())
                mc_preds_arr = np.array(mc_preds)          # (n_iter, B, 2)
                mean_prob = mc_preds_arr.mean(axis=0)      # (B, 2)
                std_prob = mc_preds_arr.std(axis=0)        # (B, 2)
                model.eval()
                scores = acq_fn(mean_prob, std_prob=std_prob, mc_predictions=mc_preds_arr)
            else:
                logits = model(batch_features)
                mean_prob = torch.softmax(logits, dim=1).cpu().numpy()
                std_prob = None
                scores = acq_fn(mean_prob)

            all_labels.extend(np.argmax(mean_prob, axis=1))
            all_proba.extend(mean_prob[:, 1])
            all_scores.extend(scores)

    torch.cuda.empty_cache()
    return (
        np.array(all_labels),
        np.array(all_proba),
        np.array(all_scores),
    )


def predict_with_molformer(
    model: torch.nn.Module,
    dataloader: DataLoader,
    acquisition_function: AcqFnName = "greedy",
    n_mc_iter: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference on a MoLFormer model (SMILES-based).

    Args:
        model: Trained MoLFormer variant (MoLFormer / Enhanced / Advanced).
        dataloader: DataLoader yielding dicts with ``input_ids``,
            ``attention_mask``, and ``labels`` keys.
        acquisition_function: Which acquisition scoring to apply.
        n_mc_iter: Number of MC-Dropout passes for uncertainty-based functions.

    Returns:
        ``(predicted_labels, predicted_proba, scores)`` — all 1-D numpy arrays.
    """
    device = next(model.parameters()).device
    model.eval()

    acq_fn = AcquisitionFunction(acquisition_function)
    needs_mc = acquisition_function in {"ucb", "unc", "bald"}

    all_labels: list = []
    all_proba: list = []
    all_scores: list = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="MoLFormer Predict"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            if needs_mc:
                mc_preds = []
                for _ in range(n_mc_iter):
                    model.train()
                    logits = model(input_ids, attention_mask=attention_mask)
                    mc_preds.append(torch.softmax(logits, dim=1).cpu().numpy())
                mc_preds_arr = np.array(mc_preds)
                mean_prob = mc_preds_arr.mean(axis=0)
                std_prob = mc_preds_arr.std(axis=0)
                model.eval()
                scores = acq_fn(mean_prob, std_prob=std_prob, mc_predictions=mc_preds_arr)
            else:
                logits = model(input_ids, attention_mask=attention_mask)
                mean_prob = torch.softmax(logits, dim=1).cpu().numpy()
                scores = acq_fn(mean_prob)

            all_labels.extend(np.argmax(mean_prob, axis=1))
            all_proba.extend(mean_prob[:, 1])
            all_scores.extend(scores)

    torch.cuda.empty_cache()
    return (
        np.array(all_labels),
        np.array(all_proba),
        np.array(all_scores),
    )
