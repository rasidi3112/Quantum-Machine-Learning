"""Training loop of the hybrid VQC and its ablations."""

from __future__ import annotations

import copy

import torch
from torch import nn
from torch.utils.data import DataLoader

from qml_app.config import TrainingConfig
from qml_app.data import DataSplits, Split, make_loader
from qml_app.models import HybridVariationalClassifier
from qml_app.utils.logging_utils import get_logger

History = dict[str, list[float]]

_OPTIMIZERS = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}


def resolve_device(preference: str) -> torch.device:
    """Select the torch device.

    The simulator needs complex double precision, which MPS lacks, so Apple
    Silicon always falls back to the CPU, as in the paper's experiments.
    """
    if preference == "mps":
        get_logger().warning("MPS lacks complex128 support; using the CPU instead.")
        return torch.device("cpu")
    if preference == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("training.device is 'cuda' but no CUDA device is available.")
    if preference == "auto":
        preference = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(preference)


def _apply_fixed_embedding(model: HybridVariationalClassifier, split: Split) -> Split:
    """Replace the features by the outputs of an embedding that is not trained."""
    model.eval()
    with torch.no_grad():
        outputs = model.embedding(torch.as_tensor(split.features, dtype=torch.float32))
    return Split(outputs.numpy(), split.labels)


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    gradient_clip: float | None = None,
) -> tuple[float, float]:
    """Run one pass and return mean loss and accuracy; trains if given an optimizer."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for features, targets in loader:
            features, targets = features.to(device), targets.to(device)
            logits = model(features).reshape(-1)
            loss = criterion(logits, targets)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                if gradient_clip is not None:
                    nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                optimizer.step()
            total_loss += loss.item() * len(targets)
            correct += int(((logits >= 0) == targets.bool()).sum())
            count += len(targets)
    return total_loss / count, correct / count


def train_network(
    model: HybridVariationalClassifier, splits: DataSplits, cfg: TrainingConfig, seed: int
) -> History:
    """Train in place and restore the best checkpoint.

    Early stopping monitors the validation loss. The checkpoint maximises
    ``cfg.checkpoint_metric``; ties in accuracy are broken by validation loss.
    """
    logger = get_logger()
    device = resolve_device(cfg.device)
    train, val, trained = splits.train, splits.val, model
    if not any(p.requires_grad for p in model.embedding.parameters()):
        train, val = (_apply_fixed_embedding(model, split) for split in (train, val))
        trained = model.readout
    model.to(device)
    train_loader = make_loader(train, cfg.batch_size, shuffle=True, seed=seed)
    val_loader = make_loader(val, cfg.batch_size, shuffle=False)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = _OPTIMIZERS[cfg.optimizer](
        model.parameters(), lr=cfg.learning_rate, betas=(0.9, 0.999), weight_decay=cfg.weight_decay
    )
    scheduler = None
    if cfg.lr_scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=0.5, patience=max(2, cfg.patience // 2)
        )

    history: History = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_score = (-float("inf"), -float("inf"))
    best_state = copy.deepcopy(model.state_dict())
    lowest_loss, stale_epochs = float("inf"), 0

    for epoch in range(1, cfg.epochs + 1):
        train_loss, train_acc = _run_epoch(
            trained, train_loader, criterion, device, optimizer, cfg.gradient_clip
        )
        val_loss, val_acc = _run_epoch(trained, val_loader, criterion, device)
        for key, value in zip(history, (train_loss, val_loss, train_acc, val_acc), strict=True):
            history[key].append(value)
        if scheduler is not None:
            scheduler.step(val_loss)
        if epoch % cfg.log_interval == 0:
            logger.info(
                f"epoch {epoch:3d}  train_loss={train_loss:.4f}  "
                f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}"
            )

        accuracy_score = val_acc if cfg.checkpoint_metric == "val_accuracy" else 0.0
        if (accuracy_score, -val_loss) > best_score:
            best_score = (accuracy_score, -val_loss)
            best_state = copy.deepcopy(model.state_dict())

        if val_loss < lowest_loss - cfg.min_delta:
            lowest_loss, stale_epochs = val_loss, 0
        else:
            stale_epochs += 1
            if stale_epochs >= cfg.patience:
                logger.info(f"Early stopping at epoch {epoch}.")
                break

    model.load_state_dict(best_state)
    return history
