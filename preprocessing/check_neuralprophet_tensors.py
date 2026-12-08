"""Read-only diagnostic script to inspect NeuralProphet PyTorch training DataLoader tensors."""

from pathlib import Path
import sys
from typing import Any, Dict, Iterator, List, Tuple
import numpy as np
import torch

# Ensure the project root is on sys.path when running this script directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.neuralprophet_model import create_neuralprophet_model, load_training_data
from neuralprophet.time_dataset import TimeDataset


def print_batch_structure(obj: Any, indent: int = 0, label: str = "batch") -> None:
    """Recursively print the structure and tensor shapes of a DataLoader batch."""
    pad = "  " * indent

    if isinstance(obj, torch.Tensor):
        print(f"{pad}{label}: Tensor(shape={tuple(obj.shape)}, dtype={obj.dtype})")
    elif isinstance(obj, dict):
        print(f"{pad}{label}: dict (keys={list(obj.keys())})")
        for key, value in obj.items():
            print_batch_structure(value, indent + 1, label=f"[{key!r}]")
    elif isinstance(obj, (list, tuple)):
        container_name = type(obj).__name__
        if len(obj) > 5 and all(
            not isinstance(item, (torch.Tensor, dict, list, tuple)) for item in obj
        ):
            print(
                f"{pad}{label}: {container_name} (len={len(obj)}, "
                f"item_type={type(obj[0]).__name__}, sample={obj[0]!r})"
            )
        else:
            print(f"{pad}{label}: {container_name} (len={len(obj)})")
            for idx, item in enumerate(obj):
                print_batch_structure(item, indent + 1, label=f"[{idx}]")
    else:
        print(f"{pad}{label}: {type(obj).__name__} ({obj!r})")


def iter_tensors_recursively(
    obj: Any, path: str = "batch"
) -> Iterator[Tuple[str, torch.Tensor]]:
    """Yield (path, tensor) pairs recursively from nested dicts, lists, and tuples."""
    if isinstance(obj, torch.Tensor):
        yield path, obj
    elif isinstance(obj, dict):
        for key, value in obj.items():
            yield from iter_tensors_recursively(value, f"{path}[{key!r}]")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            yield from iter_tensors_recursively(item, f"{path}[{idx}]")


def inspect_tensor(tensor: torch.Tensor) -> Dict[str, Any]:
    """Compute NaN, +Inf, -Inf counts and finite min/max for a single tensor."""
    if tensor.numel() == 0:
        return {
            "nan_count": 0,
            "pos_inf_count": 0,
            "neg_inf_count": 0,
            "min_finite": None,
            "max_finite": None,
        }

    if tensor.is_floating_point() or tensor.is_complex():
        nan_count = int(torch.isnan(tensor).sum().item())
        pos_inf_count = int(torch.isposinf(tensor).sum().item())
        neg_inf_count = int(torch.isneginf(tensor).sum().item())
        finite_mask = torch.isfinite(tensor)
        if finite_mask.any():
            finite_vals = tensor[finite_mask]
            min_finite = float(finite_vals.min().item())
            max_finite = float(finite_vals.max().item())
        else:
            min_finite = None
            max_finite = None
    else:
        # Integer or boolean tensors cannot contain NaN or Inf values
        nan_count = 0
        pos_inf_count = 0
        neg_inf_count = 0
        min_finite = float(tensor.min().item())
        max_finite = float(tensor.max().item())

    return {
        "nan_count": nan_count,
        "pos_inf_count": pos_inf_count,
        "neg_inf_count": neg_inf_count,
        "min_finite": min_finite,
        "max_finite": max_finite,
    }


def _stack_nested_samples(samples: List[Any]) -> Any:
    """Recursively stack a list of sample dicts/tensors/arrays in index order."""
    first = samples[0]
    if isinstance(first, dict):
        return {
            key: _stack_nested_samples([sample[key] for sample in samples])
            for key in first.keys()
        }
    if isinstance(first, torch.Tensor):
        return torch.stack(samples, dim=0)
    if isinstance(first, np.ndarray):
        return np.stack(samples, axis=0)
    return samples


def _count_non_finite_array(arr: Any) -> Dict[str, int]:
    """Count NaN, +Inf, and -Inf for either a torch.Tensor or numpy.ndarray."""
    if isinstance(arr, torch.Tensor):
        if arr.is_floating_point() or arr.is_complex():
            return {
                "nan": int(torch.isnan(arr).sum().item()),
                "pos_inf": int(torch.isposinf(arr).sum().item()),
                "neg_inf": int(torch.isneginf(arr).sum().item()),
            }
        return {"nan": 0, "pos_inf": 0, "neg_inf": 0}

    if isinstance(arr, np.ndarray):
        if np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.complexfloating):
            return {
                "nan": int(np.isnan(arr).sum()),
                "pos_inf": int(np.isposinf(arr).sum()),
                "neg_inf": int(np.isneginf(arr).sum()),
            }
        return {"nan": 0, "pos_inf": 0, "neg_inf": 0}

    return {"nan": 0, "pos_inf": 0, "neg_inf": 0}


def _inspect_input_entries(obj: Any, prefix: str = "") -> None:
    """Recursively print type, shape, dtype, and non-finite counts for dataset inputs."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            full_key = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, dict):
                print(f"  {full_key}: dict (keys={list(value.keys())})")
                _inspect_input_entries(value, prefix=full_key)
            else:
                counts = _count_non_finite_array(value)
                shape = getattr(value, "shape", "N/A")
                dtype = getattr(value, "dtype", "N/A")
                print(
                    f"  {full_key}: type={type(value).__name__}, "
                    f"shape={tuple(shape) if shape != 'N/A' else shape}, "
                    f"dtype={dtype}, "
                    f"NaN={counts['nan']}, "
                    f"+Inf={counts['pos_inf']}, "
                    f"-Inf={counts['neg_inf']}"
                )

                if str(key) == "lags" and isinstance(value, (torch.Tensor, np.ndarray)):
                    if isinstance(value, torch.Tensor):
                        nan_mask = torch.isnan(value)
                        if value.ndim > 1:
                            row_has_nan = nan_mask.any(
                                dim=tuple(range(1, value.ndim))
                            )
                        else:
                            row_has_nan = nan_mask
                        nan_row_indices = (
                            torch.nonzero(row_has_nan, as_tuple=False)
                            .squeeze(-1)
                            .tolist()
                        )
                    else:
                        nan_mask = np.isnan(value)
                        if value.ndim > 1:
                            row_has_nan = nan_mask.any(
                                axis=tuple(range(1, value.ndim))
                            )
                        else:
                            row_has_nan = nan_mask
                        nan_row_indices = np.flatnonzero(row_has_nan).tolist()

                    print(
                        f"    -> lags rows containing at least one NaN: "
                        f"{len(nan_row_indices)}"
                    )
                    print(
                        f"    -> first 20 lags row indices with NaN: "
                        f"{nan_row_indices[:20]}"
                    )


def inspect_dataset_directly(loader: Any) -> None:
    """Inspect loader.dataset inputs and targets directly before batch iteration."""
    dataset = loader.dataset

    print("\n" + "=" * 60)
    print("DIRECT DATASET INSPECTION (BEFORE BATCH ITERATION)")
    print("=" * 60)
    print(f"loader.dataset type   : {type(dataset).__name__}")
    print(f"loader.dataset.length : {getattr(dataset, 'length', 'N/A')}")
    print(f"len(loader.dataset)   : {len(dataset)}")

    if hasattr(dataset, "inputs") and hasattr(dataset, "targets"):
        inputs_obj = dataset.inputs
        targets_obj = dataset.targets
    elif hasattr(dataset, "combined_timedataset"):
        print(
            "Note: GlobalTimeDataset wraps samples in 'combined_timedataset' "
            "(no direct .inputs/.targets attributes); stacking samples in dataset order."
        )
        samples = dataset.combined_timedataset
        if not samples:
            print("Dataset has 0 samples.")
            return
        inputs_obj = _stack_nested_samples([item[0] for item in samples])
        targets_obj = _stack_nested_samples([item[1] for item in samples])
    else:
        print("Dataset exposes neither '.inputs/.targets' nor '.combined_timedataset'.")
        return

    print("\nDataset inputs:")
    _inspect_input_entries(inputs_obj)

    target_counts = _count_non_finite_array(targets_obj)
    target_total_non_finite = (
        target_counts["nan"] + target_counts["pos_inf"] + target_counts["neg_inf"]
    )
    target_shape = getattr(targets_obj, "shape", "N/A")
    target_dtype = getattr(targets_obj, "dtype", "N/A")
    print("\nDataset targets:")
    print(
        f"  targets: type={type(targets_obj).__name__}, "
        f"shape={tuple(target_shape) if target_shape != 'N/A' else target_shape}, "
        f"dtype={target_dtype}, "
        f"non_finite={target_total_non_finite} "
        f"(NaN={target_counts['nan']}, +Inf={target_counts['pos_inf']}, -Inf={target_counts['neg_inf']})"
    )


def check_training_tensors() -> bool:
    """Build NeuralProphet training DataLoader and inspect every batch for non-finite values."""
    print("Creating fresh NeuralProphet model...")
    model = create_neuralprophet_model()

    print("Loading NeuralProphet training dataset...")
    train_df = load_training_data()

    print("Applying temporary TimeDataset.drop_nan_after_init compatibility patch...")
    original_drop_nan_after_init = TimeDataset.drop_nan_after_init

    def patched_drop_nan_after_init(self, df, predict_steps, drop_missing):
        original_drop_nan_after_init(self, df, predict_steps, drop_missing)
        if drop_missing:
            # Rebuild sample tuples so self.samples stays aligned with filtered self.inputs
            self.samples = self._split_nested_dict(self.inputs)

    TimeDataset.drop_nan_after_init = patched_drop_nan_after_init
    try:
        print("Initializing PyTorch training DataLoader via _init_train_loader()...")
        train_loader = model._init_train_loader(train_df, num_workers=0)
    finally:
        # Restore original method so the patch remains scoped to DataLoader creation here
        TimeDataset.drop_nan_after_init = original_drop_nan_after_init

    # Inspect dataset inputs and targets directly before iterating over batches
    inspect_dataset_directly(train_loader)

    total_batches = 0
    non_finite_batches = 0
    tensor_summary: Dict[str, Dict[str, Any]] = {}

    for batch_idx, batch in enumerate(train_loader):
        total_batches += 1

        # Print structure and tensor shapes for the first batch
        if batch_idx == 0:
            print("\n" + "=" * 60)
            print("FIRST BATCH STRUCTURE AND TENSOR SHAPES")
            print("=" * 60)
            print_batch_structure(batch)

        batch_has_non_finite = False

        for tensor_path, tensor in iter_tensors_recursively(batch):
            stats = inspect_tensor(tensor)

            if tensor_path not in tensor_summary:
                tensor_summary[tensor_path] = {
                    "nan_count": 0,
                    "pos_inf_count": 0,
                    "neg_inf_count": 0,
                    "min_finite": None,
                    "max_finite": None,
                }

            entry = tensor_summary[tensor_path]
            entry["nan_count"] += stats["nan_count"]
            entry["pos_inf_count"] += stats["pos_inf_count"]
            entry["neg_inf_count"] += stats["neg_inf_count"]

            if stats["min_finite"] is not None:
                if (
                    entry["min_finite"] is None
                    or stats["min_finite"] < entry["min_finite"]
                ):
                    entry["min_finite"] = stats["min_finite"]

            if stats["max_finite"] is not None:
                if (
                    entry["max_finite"] is None
                    or stats["max_finite"] > entry["max_finite"]
                ):
                    entry["max_finite"] = stats["max_finite"]

            if (
                stats["nan_count"] > 0
                or stats["pos_inf_count"] > 0
                or stats["neg_inf_count"] > 0
            ):
                batch_has_non_finite = True

        if batch_has_non_finite:
            non_finite_batches += 1

    print("\n" + "=" * 60)
    print("TENSOR INSPECTION SUMMARY ACROSS ALL BATCHES")
    print("=" * 60)
    print(f"Total batches inspected          : {total_batches}")
    print(f"Batches with non-finite values   : {non_finite_batches}")
    print("\nPer-tensor statistics:")

    for tensor_path, stats in tensor_summary.items():
        min_str = (
            f"{stats['min_finite']:.6f}" if stats["min_finite"] is not None else "N/A"
        )
        max_str = (
            f"{stats['max_finite']:.6f}" if stats["max_finite"] is not None else "N/A"
        )
        print(
            f"  {tensor_path}: "
            f"NaN={stats['nan_count']}, "
            f"+Inf={stats['pos_inf_count']}, "
            f"-Inf={stats['neg_inf_count']}, "
            f"min_finite={min_str}, "
            f"max_finite={max_str}"
        )

    passed = total_batches > 0 and non_finite_batches == 0
    print("\n" + "=" * 60)
    print(f"FINAL RESULT: {'PASS' if passed else 'FAIL'}")
    print("=" * 60)
    return passed


def main() -> None:
    check_training_tensors()


if __name__ == "__main__":
    main()
