"""Continuation training script for the PyTorch CNN-GRU load forecasting model.

Important note on continuation behavior:
    The previous training run was interrupted after Epoch 29 and saved only the best
    model weights (`saved_models/cnn_gru_model.pth`) without optimizer state, epoch
    history, or a resumable checkpoint. Therefore, starting from `cnn_gru_model.pth`
    is a continuation from the saved best weights using a freshly initialized Adam
    optimizer (lr=0.001), NOT an exact resume of the previous optimizer state.

    Once continuation begins, this script saves a full resumable checkpoint
    (`saved_models/cnn_gru_checkpoint.pth`) and metrics CSV after every completed
    epoch. Subsequent runs automatically resume from `completed_epoch + 1` with the
    saved optimizer state and training history.
"""

import copy
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Ensure the project root is on sys.path when running this script directly on Windows
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.cnn_gru_model import CNNGRU

# Fixed configuration matching the original CNN-GRU training setup
SEED = 42
INPUT_LENGTH = 168
FORECAST_HORIZON = 24
BATCH_SIZE = 256
LEARNING_RATE = 0.001
CONTINUATION_START_EPOCH = 30
MAX_EPOCHS = 50
EARLY_STOPPING_PATIENCE = 7

REQUIRED_CHECKPOINT_KEYS = {
    "model_state_dict",
    "optimizer_state_dict",
    "completed_epoch",
    "best_validation_loss",
    "best_epoch",
    "epochs_without_improvement",
    "training_history",
}


def set_seed(seed: int = SEED) -> None:
    """Set random seeds for reproducible CPU execution."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_npz_dataset(npz_path: Path, split_name: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load and validate X and y arrays from a prepared .npz file."""
    if not npz_path.exists():
        raise FileNotFoundError(f"[{split_name}] Dataset file not found: {npz_path}")

    with np.load(npz_path) as data:
        if "X" not in data.files or "y" not in data.files:
            raise ValueError(
                f"[{split_name}] Expected 'X' and 'y' arrays in {npz_path}, found {data.files}."
            )

        X_np = data["X"]
        y_np = data["y"]

    if X_np.ndim != 3 or X_np.shape[1:] != (INPUT_LENGTH, 1):
        raise ValueError(
            f"[{split_name}] Invalid X shape {X_np.shape}; expected (samples, {INPUT_LENGTH}, 1)."
        )

    if y_np.ndim != 2 or y_np.shape[1:] != (FORECAST_HORIZON,):
        raise ValueError(
            f"[{split_name}] Invalid y shape {y_np.shape}; expected (samples, {FORECAST_HORIZON})."
        )

    if X_np.shape[0] != y_np.shape[0] or X_np.shape[0] == 0:
        raise ValueError(
            f"[{split_name}] Sample count mismatch or empty split: X={X_np.shape}, y={y_np.shape}."
        )

    if not np.isfinite(X_np).all() or not np.isfinite(y_np).all():
        raise ValueError(f"[{split_name}] Dataset contains NaN or infinite values.")

    return torch.tensor(X_np, dtype=torch.float32), torch.tensor(y_np, dtype=torch.float32)


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Run one training epoch and return sample-weighted average MSE loss."""
    model.train()
    total_loss = 0.0
    total_samples = 0

    for batch_X, batch_y in dataloader:
        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad()
        predictions = model(batch_X)
        loss = criterion(predictions, batch_y)
        loss.backward()
        optimizer.step()

        batch_size = batch_X.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


def evaluate_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Evaluate the model without gradients and return sample-weighted average MSE loss."""
    model.eval()
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for batch_X, batch_y in dataloader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            predictions = model(batch_X)
            loss = criterion(predictions, batch_y)

            batch_size = batch_X.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

    return total_loss / total_samples


def load_saved_best_weights(
    model: nn.Module, model_path: Path, device: torch.device
) -> None:
    """Load saved best weights strictly into CNNGRU; never allow random initialization."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved best model weights not found at '{model_path}'. "
            "Cannot continue training without the previously saved model."
        )

    try:
        loaded_obj = torch.load(model_path, map_location=device)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load saved model weights from '{model_path}': {exc}"
        ) from exc

    if not isinstance(loaded_obj, dict):
        raise ValueError(
            f"Incompatible model file '{model_path}': expected a state_dict mapping, "
            f"got {type(loaded_obj).__name__}."
        )

    try:
        model.load_state_dict(loaded_obj, strict=True)
    except Exception as exc:
        raise RuntimeError(
            f"Saved weights in '{model_path}' are incompatible with CNNGRU: {exc}"
        ) from exc


def load_resumable_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Dict[str, Any]:
    """Load and validate a resumable training checkpoint."""
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load checkpoint '{checkpoint_path}': {exc}"
        ) from exc

    if not isinstance(checkpoint, dict):
        raise ValueError(
            f"Incompatible checkpoint '{checkpoint_path}': expected dict, "
            f"got {type(checkpoint).__name__}."
        )

    missing_keys = REQUIRED_CHECKPOINT_KEYS - set(checkpoint.keys())
    if missing_keys:
        raise ValueError(
            f"Incompatible checkpoint '{checkpoint_path}': missing keys {sorted(missing_keys)}."
        )

    try:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    except Exception as exc:
        raise RuntimeError(
            f"Checkpoint model_state_dict in '{checkpoint_path}' is incompatible with CNNGRU: {exc}"
        ) from exc

    try:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    except Exception as exc:
        raise RuntimeError(
            f"Checkpoint optimizer_state_dict in '{checkpoint_path}' is incompatible with Adam: {exc}"
        ) from exc

    completed_epoch = checkpoint["completed_epoch"]
    best_epoch = checkpoint["best_epoch"]
    best_validation_loss = checkpoint["best_validation_loss"]
    epochs_without_improvement = checkpoint["epochs_without_improvement"]
    training_history = checkpoint["training_history"]

    if not isinstance(completed_epoch, int) or completed_epoch < CONTINUATION_START_EPOCH:
        raise ValueError(
            f"Invalid checkpoint 'completed_epoch': {completed_epoch}."
        )
    if not isinstance(best_epoch, int) or best_epoch < 0:
        raise ValueError(f"Invalid checkpoint 'best_epoch': {best_epoch}.")
    if not isinstance(epochs_without_improvement, int) or epochs_without_improvement < 0:
        raise ValueError(
            f"Invalid checkpoint 'epochs_without_improvement': {epochs_without_improvement}."
        )
    if not isinstance(best_validation_loss, (int, float)) or not np.isfinite(
        best_validation_loss
    ):
        raise ValueError(
            f"Invalid checkpoint 'best_validation_loss': {best_validation_loss}."
        )
    if not isinstance(training_history, list):
        raise ValueError("Invalid checkpoint 'training_history': expected a list.")

    return {
        "completed_epoch": int(completed_epoch),
        "best_validation_loss": float(best_validation_loss),
        "best_epoch": int(best_epoch),
        "epochs_without_improvement": int(epochs_without_improvement),
        "training_history": list(training_history),
    }


def save_resumable_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    completed_epoch: int,
    best_validation_loss: float,
    best_epoch: int,
    epochs_without_improvement: int,
    training_history: List[Dict[str, float]],
) -> None:
    """Persist full training state so a future run can resume cleanly."""
    checkpoint_payload = {
        "model_state_dict": copy.deepcopy(model.state_dict()),
        "optimizer_state_dict": copy.deepcopy(optimizer.state_dict()),
        "completed_epoch": completed_epoch,
        "best_validation_loss": best_validation_loss,
        "best_epoch": best_epoch,
        "epochs_without_improvement": epochs_without_improvement,
        "training_history": list(training_history),
    }
    torch.save(checkpoint_payload, checkpoint_path)


def save_metrics_csv(
    metrics_path: Path, training_history: List[Dict[str, float]]
) -> None:
    """Save epoch-by-epoch training and validation MSE history to CSV."""
    metrics_df = pd.DataFrame(
        training_history, columns=["epoch", "train_loss", "validation_loss"]
    )
    metrics_df.to_csv(metrics_path, index=False)


def main() -> None:
    """Continue or resume CNN-GRU training on train and validation datasets only."""
    set_seed(SEED)
    device = torch.device("cpu")

    data_dir = PROJECT_ROOT / "dataset" / "processed" / "cnn_gru"
    train_path = data_dir / "train.npz"
    val_path = data_dir / "validation.npz"

    saved_models_dir = PROJECT_ROOT / "saved_models"
    outputs_dir = PROJECT_ROOT / "outputs"
    saved_models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    model_save_path = saved_models_dir / "cnn_gru_model.pth"
    checkpoint_save_path = saved_models_dir / "cnn_gru_checkpoint.pth"
    metrics_save_path = outputs_dir / "cnn_gru_training_metrics.csv"

    # Load only train and validation splits; never load or evaluate the test dataset
    X_train, y_train = load_npz_dataset(train_path, "train")
    X_val, y_val = load_npz_dataset(val_path, "validation")

    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)

    train_generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=train_generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = CNNGRU().to(device)
    criterion = nn.MSELoss()
    # Fresh Adam optimizer is required when continuing from weights-only saved_models/cnn_gru_model.pth
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print(f"Device used             : {device}")
    print(f"Training dataset size   : {len(train_dataset)}")
    print(f"Validation dataset size : {len(val_dataset)}")
    print("-" * 70)

    if checkpoint_save_path.exists():
        # Exact resume from a previously saved continuation checkpoint
        state = load_resumable_checkpoint(
            checkpoint_save_path, model, optimizer, device
        )
        completed_epoch = state["completed_epoch"]
        start_epoch = completed_epoch + 1
        best_val_loss = state["best_validation_loss"]
        best_epoch = state["best_epoch"]
        epochs_without_improvement = state["epochs_without_improvement"]
        training_history = state["training_history"]

        print(f"Mode                    : Resuming from checkpoint ({checkpoint_save_path})")
        print(f"Last completed epoch    : {completed_epoch}")
        print(f"Starting epoch          : {start_epoch}")
        print(f"Best validation loss    : {best_val_loss:.6f} (epoch {best_epoch})")
    else:
        # Continuation from saved best weights (NOT an exact resume of prior optimizer state)
        load_saved_best_weights(model, model_save_path, device)

        # Measure loaded model's validation loss first so worse continuation weights
        # never overwrite the existing saved best model
        baseline_val_loss = evaluate_epoch(model, val_loader, criterion, device)

        # Previous run was interrupted at Epoch 29, but the exact epoch of the
        # saved best weights is unknown, so initialize best_epoch = 0.
        completed_epoch = 29
        start_epoch = CONTINUATION_START_EPOCH
        best_val_loss = baseline_val_loss
        best_epoch = 0
        epochs_without_improvement = 0
        training_history = []

        print(
            f"Mode                    : Starting continuation from saved best model ({model_save_path})"
        )
        print("Note                    : Using fresh Adam optimizer (lr=0.001); prior optimizer state was not saved.")
        print(
            f"Baseline validation loss: {baseline_val_loss:.6f} "
            "(previous saved best model; original epoch unknown)"
        )
        print(f"Starting epoch          : {start_epoch}")

    print(f"Checkpoint path         : {checkpoint_save_path}")
    print("-" * 70)

    early_stopped = epochs_without_improvement >= EARLY_STOPPING_PATIENCE

    if early_stopped:
        print(
            f"Early stopping patience ({EARLY_STOPPING_PATIENCE}) already reached at "
            f"epoch {completed_epoch}. No additional epochs will be run."
        )
    elif start_epoch > MAX_EPOCHS:
        print(
            f"Target maximum epoch ({MAX_EPOCHS}) already reached at "
            f"epoch {completed_epoch}. No additional epochs will be run."
        )
    else:
        for epoch in range(start_epoch, MAX_EPOCHS + 1):
            train_loss = train_one_epoch(
                model, train_loader, criterion, optimizer, device
            )
            val_loss = evaluate_epoch(model, val_loader, criterion, device)

            training_history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "validation_loss": val_loss,
                }
            )

            improved = val_loss < best_val_loss
            if improved:
                best_val_loss = val_loss
                best_epoch = epoch
                epochs_without_improvement = 0
                # Overwrite saved best model only when validation loss strictly improves
                torch.save(copy.deepcopy(model.state_dict()), model_save_path)
            else:
                epochs_without_improvement += 1

            completed_epoch = epoch

            # Persist checkpoint and metrics CSV after every completed continuation epoch
            save_resumable_checkpoint(
                checkpoint_path=checkpoint_save_path,
                model=model,
                optimizer=optimizer,
                completed_epoch=completed_epoch,
                best_validation_loss=best_val_loss,
                best_epoch=best_epoch,
                epochs_without_improvement=epochs_without_improvement,
                training_history=training_history,
            )
            save_metrics_csv(metrics_save_path, training_history)

            status_note = " [BEST SAVED]" if improved else ""
            print(
                f"Epoch {epoch:02d}/{MAX_EPOCHS:02d} | "
                f"train_loss: {train_loss:.6f} | "
                f"validation_loss: {val_loss:.6f} | "
                f"best_val_loss: {best_val_loss:.6f} | "
                f"checkpoint: {checkpoint_save_path.name}{status_note}"
            )

            if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
                early_stopped = True
                print(
                    f"Early stopping triggered at epoch {epoch:02d} "
                    f"(no validation improvement for {EARLY_STOPPING_PATIENCE} consecutive epochs)."
                )
                break

    # Ensure metrics CSV exists even if resumed after completion with existing history
    if training_history and not metrics_save_path.exists():
        save_metrics_csv(metrics_save_path, training_history)

    print("-" * 70)
    print(f"Starting epoch          : {start_epoch}")
    print(f"Completed epoch         : {completed_epoch}")
    if training_history:
        last_record = training_history[-1]
        print(f"Last training loss      : {last_record['train_loss']:.6f}")
        print(f"Last validation loss    : {last_record['validation_loss']:.6f}")
    print(f"Best validation loss    : {best_val_loss:.6f}")
    print(f"Best epoch              : {best_epoch}")
    print(f"Early stopping occurred : {early_stopped}")
    print(f"Saved best model path   : {model_save_path}")
    print(f"Checkpoint path         : {checkpoint_save_path}")
    print(f"Saved metrics CSV path  : {metrics_save_path}")


if __name__ == "__main__":
    main()
