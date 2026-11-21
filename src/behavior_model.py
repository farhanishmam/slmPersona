"""Small shared behavioral predictor, initialized randomly and trained on CPU.

This is a structured supervised baseline, not a language model or a reproduction
of CORE. Inputs contain no participant identifiers. Numerical transforms are
estimated on training targets only; validation is used only for early stopping.
Missing question branches are masked, with equal task weight within each person.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


DEFAULT_CONFIG = {
    "hidden": 128, "dropout": 0.15, "profile_dropout": 0.2,
    "max_epochs": 200, "patience": 20, "min_delta": 1e-5,
    "batch_size": 64, "learning_rate": 1e-3, "weight_decay": 1e-3,
    "seed": 42, "threads": 4, "checkpoint_every": 5,
}


def _specs(specs):
    result = [dict(s) for s in specs]
    if not result or len({s["key"] for s in result}) != len(result):
        raise ValueError("Target specifications need nonempty unique keys")
    for s in result:
        if not s.get("task"):
            raise ValueError("Every target needs a task")
        if s["kind"] == "categorical":
            if int(s["n_classes"]) != s["n_classes"] or s["n_classes"] < 2:
                raise ValueError("Categorical targets need at least two classes")
            s["n_classes"] = int(s["n_classes"])
        elif s["kind"] == "bounded":
            lo, hi = float(s["minimum"]), float(s["maximum"])
            if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
                raise ValueError("Bounded targets need finite increasing bounds")
            s["minimum"], s["maximum"] = lo, hi
        elif s["kind"] != "unbounded":
            raise ValueError(f"Unknown target kind: {s['kind']}")
    return result


class TargetTransform:
    """Serializable training-only target scales, never refitted on validation."""

    def __init__(self, specs, records):
        self.specs = _specs(specs)
        self.records = [dict(r) for r in records]
        if len(self.records) != len(self.specs):
            raise ValueError("Target transform coverage differs from specifications")

    @classmethod
    def fit(cls, train_y, specs):
        specs = _specs(specs)
        y = np.asarray(train_y, dtype=np.float64)
        if y.ndim != 2 or y.shape[1] != len(specs) or np.isinf(y).any():
            raise ValueError("Training targets must be N by H, with NaN only for missing values")
        records = []
        for j, spec in enumerate(specs):
            values = y[np.isfinite(y[:, j]), j]
            if not len(values):
                raise ValueError(f"No training labels for target {spec['key']}")
            record = {"observed": int(len(values))}
            if spec["kind"] == "unbounded":
                # Lower median avoids overflow when averaging two enormous values.
                scale = max(1.0, float(np.quantile(np.abs(values), .5, method="lower")))
                record.update(scale=scale, raw_min=float(values.min()), raw_max=float(values.max()),
                              encoded_min=float(np.arcsinh(values.min() / scale)),
                              encoded_max=float(np.arcsinh(values.max() / scale)))
            records.append(record)
        transform = cls(specs, records)
        transform.encode(y)  # Validate category and numeric ranges before fitting.
        return transform

    def encode(self, raw_y):
        y = np.asarray(raw_y, dtype=np.float64)
        if y.ndim != 2 or y.shape[1] != len(self.specs) or np.isinf(y).any():
            raise ValueError("Targets must be N by H, with NaN only for missing values")
        encoded = np.full(y.shape, np.nan, dtype=np.float32)
        for j, (spec, record) in enumerate(zip(self.specs, self.records)):
            mask = np.isfinite(y[:, j])
            values = y[mask, j]
            if spec["kind"] == "categorical":
                if np.any(values != np.floor(values)) or np.any((values < 1) | (values > spec["n_classes"])):
                    raise ValueError(f"Invalid categorical label for {spec['key']}")
                values = values - 1
            elif spec["kind"] == "bounded":
                lo, hi = spec["minimum"], spec["maximum"]
                if np.any((values < lo) | (values > hi)):
                    raise ValueError(f"Out-of-range numeric label for {spec['key']}")
                values = (values - lo) / (hi - lo)
            else:
                values = np.arcsinh(values / record["scale"])
            encoded[mask, j] = values
        if not np.isfinite(encoded[np.isfinite(y)]).all():
            raise ValueError("Target transformation produced a nonfinite number")
        return encoded

    def to_dict(self):
        return {"specs": self.specs, "records": self.records}

    @classmethod
    def from_dict(cls, value):
        return cls(value["specs"], value["records"])


class BehaviorMLP(nn.Module):
    def __init__(self, input_dim, specs, hidden=128, dropout=0.15, transform=None, query_dim=0):
        super().__init__()
        self.specs = _specs(specs)
        self.input_dim, self.hidden, self.dropout = int(input_dim), int(hidden), float(dropout)
        self.query_dim = int(query_dim)
        self.transform = transform
        if self.input_dim < 1 or self.hidden < 1 or self.query_dim < 0 or not 0 <= self.dropout < 1:
            raise ValueError("Invalid model dimensions or dropout")
        self.tasks = sorted({s["task"] for s in self.specs})
        sizes = [int(s["n_classes"]) if s["kind"] == "categorical" else 1 for s in self.specs]
        cats = [j for j, s in enumerate(self.specs) if s["kind"] == "categorical"]
        nums = [j for j, s in enumerate(self.specs) if s["kind"] != "categorical"]
        self.register_buffer("task_index", torch.tensor([self.tasks.index(s["task"]) for s in self.specs]))
        self.register_buffer("cat_index", torch.tensor(cats, dtype=torch.long))
        self.register_buffer("num_index", torch.tensor(nums, dtype=torch.long))
        max_classes = max([sizes[j] for j in cats], default=1)
        self.register_buffer("cat_valid", torch.tensor(
            [[k < sizes[j] for k in range(max_classes)] for j in cats],
            dtype=torch.bool).reshape(len(cats), max_classes))
        self.register_buffer("cat_normalizer", torch.tensor([math.log(sizes[j]) for j in cats]))
        self.register_buffer("num_bounded", torch.tensor([self.specs[j]["kind"] == "bounded" for j in nums]))
        self.person_encoder = nn.Sequential(
            nn.Linear(self.input_dim + 1, self.hidden), nn.ReLU(), nn.Dropout(self.dropout),
            nn.Linear(self.hidden, self.hidden), nn.ReLU(), nn.Dropout(self.dropout),
        )
        self.head_embedding = nn.Embedding(len(self.specs), 16)
        self.decoder = nn.Sequential(
            nn.Linear(self.hidden + 16 + self.query_dim, max(32, self.hidden // 2)), nn.ReLU(),
            nn.Linear(max(32, self.hidden // 2), max_classes),
        )

    def forward(self, x, present=True, query=None):
        """Mask absent support while retaining each recipient's query features."""
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError("Feature dimensions differ from the fitted model")
        if isinstance(present, bool):
            flag = x.new_full((len(x), 1), float(present))
        else:
            flag = torch.as_tensor(present, dtype=x.dtype, device=x.device).reshape(-1, 1)
            if len(flag) != len(x) or not torch.all((flag == 0) | (flag == 1)):
                raise ValueError("Profile presence must be one boolean per row")
        if query is None:
            if self.query_dim:
                raise ValueError("This model requires recipient query features")
            query = x.new_zeros((len(x), len(self.specs), 0))
        else:
            query = torch.as_tensor(query, dtype=x.dtype, device=x.device)
            if query.shape != (len(x), len(self.specs), self.query_dim) or not torch.isfinite(query).all():
                raise ValueError("Query features must be finite N by H by Q values")
        person = self.person_encoder(torch.cat((x * flag, flag), dim=1))
        person = person[:, None, :].expand(-1, len(self.specs), -1)
        head = self.head_embedding.weight[None, :, :].expand(len(x), -1, -1)
        return self.decoder(torch.cat((person, head, query), dim=-1))

    def category_logits(self, outputs):
        return outputs[:, self.cat_index, :].masked_fill(~self.cat_valid[None, :, :], -torch.inf)

    def numeric_outputs(self, outputs):
        values = outputs[:, self.num_index, 0]
        return torch.where(self.num_bounded[None, :], values.sigmoid(), values)

    def loss(self, outputs, encoded_y, return_per_person=False):
        """Mean within each task, then equal task and participant weighting."""
        if encoded_y.shape != (len(outputs), len(self.specs)):
            raise ValueError("Target dimensions differ from the fitted model")
        mask = torch.isfinite(encoded_y)
        if not mask.any(dim=1).all():
            raise ValueError("Each participant must have observed targets")
        safe_y = torch.where(mask, encoded_y, torch.zeros_like(encoded_y))
        losses = outputs.new_zeros(encoded_y.shape)
        if len(self.cat_index):
            logits = self.category_logits(outputs)
            category_loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), safe_y[:, self.cat_index].long().reshape(-1),
                reduction="none").reshape(len(outputs), -1) / self.cat_normalizer
            losses = losses.index_copy(1, self.cat_index, category_loss)
        if len(self.num_index):
            numeric_loss = (self.numeric_outputs(outputs) - safe_y[:, self.num_index]).abs()
            losses = losses.index_copy(1, self.num_index, numeric_loss)
        losses = losses * mask
        task_index = self.task_index[None, :].expand(len(outputs), -1)
        totals = outputs.new_zeros((len(outputs), len(self.tasks))).scatter_add(1, task_index, losses)
        counts = outputs.new_zeros(totals.shape).scatter_add(1, task_index, mask.to(outputs.dtype))
        observed_tasks = counts > 0
        per_person = (totals / counts.clamp_min(1)).sum(dim=1) / observed_tasks.sum(dim=1)
        return per_person if return_per_person else per_person.mean()

    def raw_predictions(self, outputs):
        if self.transform is None:
            raise ValueError("Prediction requires the fitted training target transform")
        result = np.zeros((len(outputs), len(self.specs)), dtype=np.float64)
        if len(self.cat_index):
            probs = self.category_logits(outputs).softmax(dim=-1)
            modes = probs.argmax(dim=-1)
            medians = (probs.cumsum(dim=-1) >= 0.5).to(torch.int64).argmax(dim=-1)
            for k, j in enumerate(self.cat_index.tolist()):
                # Median minimizes absolute rank error for v6 ordinal fields.
                selected = medians[:, k] if self.specs[j].get("score_type") == "ordinal" else modes[:, k]
                result[:, j] = selected.detach().cpu().numpy() + 1
        if len(self.num_index):
            numeric = self.numeric_outputs(outputs).detach().cpu().numpy().astype(np.float64)
            for k, j in enumerate(self.num_index.tolist()):
                spec, record = self.specs[j], self.transform.records[j]
                if spec["kind"] == "bounded":
                    result[:, j] = numeric[:, k] * (spec["maximum"] - spec["minimum"]) + spec["minimum"]
                else:
                    z = np.clip(numeric[:, k], record["encoded_min"], record["encoded_max"])
                    result[:, j] = np.clip(np.sinh(z) * record["scale"], record["raw_min"], record["raw_max"])
        if not np.isfinite(result).all():
            raise ValueError("Model generated nonfinite predictions")
        return result


def _atomic_json(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=path.name + ".", suffix=".partial", delete=False) as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
        temporary = Path(f.name)
    temporary.replace(path)


def _atomic_checkpoint(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".partial", delete=False) as f:
        torch.save(value, f)
        f.flush()
        os.fsync(f.fileno())
        temporary = Path(f.name)
    temporary.replace(path)


def _config(config):
    unknown = set(config) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"Unknown training configuration fields: {sorted(unknown)}")
    c = {**DEFAULT_CONFIG, **config}
    for name in ("hidden", "max_epochs", "patience", "batch_size", "threads", "checkpoint_every"):
        if not isinstance(c[name], int) or c[name] <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if not isinstance(c["seed"], int) or c["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    for name in ("dropout", "profile_dropout"):
        if not 0 <= c[name] < 1:
            raise ValueError(f"{name} must be in [0,1)")
    for name in ("learning_rate", "weight_decay", "min_delta"):
        if not math.isfinite(c[name]) or c[name] < 0 or (name == "learning_rate" and c[name] == 0):
            raise ValueError(f"Invalid {name}")
    return c


def _features(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Features must be a nonempty finite N by D matrix")
    return np.ascontiguousarray(x)


def _query(x, n_rows, n_heads, query_dim=None):
    if x is None:
        if query_dim:
            raise ValueError("Both training and validation need recipient query features")
        return np.zeros((n_rows, n_heads, 0), dtype=np.float32)
    x = np.asarray(x, dtype=np.float32)
    if (x.ndim != 3 or x.shape[:2] != (n_rows, n_heads) or not np.isfinite(x).all()
            or (query_dim is not None and x.shape[2] != query_dim)):
        raise ValueError("Query features must be finite N by H by Q values")
    return np.ascontiguousarray(x)


def fit(train_x, train_y, val_x, val_y, specs, config, outdir, train_query=None, val_query=None):
    """Fit one candidate; refuse to overwrite any previous run.

    ``last.pt`` includes optimizer and RNG state for an explicit future recovery.
    Automatic resume is intentionally not implemented: callers must inspect an
    interruption and preserve its evidence before selecting a fresh run path.
    """
    c, specs = _config(config), _specs(specs)
    tx, vx = _features(train_x), _features(val_x)
    ty, vy = np.asarray(train_y, dtype=np.float64), np.asarray(val_y, dtype=np.float64)
    if tx.shape[1] != vx.shape[1] or ty.shape != (len(tx), len(specs)) or vy.shape != (len(vx), len(specs)):
        raise ValueError("Feature and target dimensions do not match")
    tq = _query(train_query, len(tx), len(specs))
    vq = _query(val_query, len(vx), len(specs), query_dim=tq.shape[2])
    transform = TargetTransform.fit(ty, specs)
    ety, evy = transform.encode(ty), transform.encode(vy)
    if not np.isfinite(ety).any(axis=1).all() or not np.isfinite(evy).any(axis=1).all():
        raise ValueError("Every training and validation participant needs observed labels")
    outdir = Path(outdir)
    if outdir.exists() and any(outdir.iterdir()):
        raise ValueError("Training output exists; preserve it and choose a fresh directory")
    outdir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(c["threads"])
    random.seed(c["seed"])
    np.random.seed(c["seed"])
    torch.manual_seed(c["seed"])
    torch.use_deterministic_algorithms(True)
    model = BehaviorMLP(tx.shape[1], specs, c["hidden"], c["dropout"], transform, query_dim=tq.shape[2])
    optimizer = torch.optim.AdamW(model.parameters(), lr=c["learning_rate"], weight_decay=c["weight_decay"])
    identity = {
        "config": c, "target_specs": specs, "input_dim": tx.shape[1], "query_dim": tq.shape[2],
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "data_sha256": {name: hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
                        for name, arr in (("train_x", tx), ("train_y", ty), ("validation_x", vx), ("validation_y", vy),
                                          ("train_query", tq), ("validation_query", vq))},
        "environment": {"torch": str(torch.__version__), "numpy": np.__version__, "device": "cpu"},
    }
    _atomic_json(outdir / "training_identity.json", identity)
    tensors = [torch.from_numpy(a) for a in (tx, ety, vx, evy)]
    tx_t, ty_t, vx_t, vy_t = tensors
    tq_t, vq_t = torch.from_numpy(tq), torch.from_numpy(vq)
    history, best_loss, best_epoch, stale = [], math.inf, 0, 0
    started = time.monotonic()

    def checkpoint(epoch, validation_loss, include_optimizer=False):
        value = {"schema_version": 1, "model_state": model.state_dict(), "identity": identity,
                 "target_transform": transform.to_dict(), "epoch": epoch,
                 "validation_loss": validation_loss, "best_epoch": best_epoch, "best_validation_loss": best_loss}
        if include_optimizer:
            value.update(optimizer_state=optimizer.state_dict(), torch_rng_state=torch.get_rng_state(),
                         history=history, stale_epochs=stale)
        return value

    try:
        for epoch in range(1, c["max_epochs"] + 1):
            model.train()
            order = torch.randperm(len(tx_t))
            total, seen = 0.0, 0
            for indices in order.split(c["batch_size"]):
                optimizer.zero_grad(set_to_none=True)
                presence = torch.rand((len(indices), 1)) >= c["profile_dropout"]
                loss = model.loss(model(tx_t[indices], presence, tq_t[indices]), ty_t[indices])
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training loss")
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                total += float(loss.detach()) * len(indices)
                seen += len(indices)
            model.eval()
            with torch.inference_mode():
                val_losses = [model.loss(model(x, query=q), y, return_per_person=True)
                              for x, y, q in zip(vx_t.split(c["batch_size"]), vy_t.split(c["batch_size"]),
                                                 vq_t.split(c["batch_size"]))]
                val_loss = float(torch.cat(val_losses).mean())
            if not math.isfinite(val_loss):
                raise RuntimeError("Nonfinite validation loss")
            history.append({"epoch": epoch, "training_loss": total / seen, "validation_loss": val_loss})
            if val_loss < best_loss - c["min_delta"]:
                best_loss, best_epoch, stale = val_loss, epoch, 0
                _atomic_checkpoint(outdir / "best.pt", checkpoint(epoch, val_loss))
            else:
                stale += 1
            status = {"status": "training", "epoch": epoch, "best_epoch": best_epoch,
                      "best_validation_loss": best_loss, "validation_loss": val_loss,
                      "elapsed_seconds": time.monotonic() - started}
            _atomic_json(outdir / "training_status.json", status)
            if epoch == 1 or epoch % c["checkpoint_every"] == 0 or stale >= c["patience"] or epoch == c["max_epochs"]:
                _atomic_checkpoint(outdir / "last.pt", checkpoint(epoch, val_loss, include_optimizer=True))
                _atomic_json(outdir / "history.json", history)
                print(f"epoch={epoch} train_loss={total / seen:.6f} validation_loss={val_loss:.6f} best_epoch={best_epoch}", flush=True)
            if stale >= c["patience"]:
                break
        summary = {"status": "complete", "best_epoch": best_epoch, "best_validation_loss": best_loss,
                   "epochs_completed": epoch, "parameter_count": sum(p.numel() for p in model.parameters()),
                   "checkpoint": str(outdir / "best.pt"), "config": c,
                   "selection_rule": "Minimum validation own-profile loss, with earliest checkpoint within min_delta",
                   "elapsed_seconds": time.monotonic() - started}
        _atomic_json(outdir / "summary.json", summary)
        _atomic_json(outdir / "training_status.json", summary)
        return summary
    except BaseException as exc:
        _atomic_json(outdir / "training_status.json", {"status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                     "error": str(exc), "completed_epochs": len(history), "elapsed_seconds": time.monotonic() - started})
        raise


def load_checkpoint(path):
    saved = torch.load(Path(path), map_location="cpu", weights_only=True)
    if saved.get("schema_version") != 1:
        raise ValueError("Unsupported behavioral checkpoint")
    identity, transform = saved["identity"], TargetTransform.from_dict(saved["target_transform"])
    if identity["target_specs"] != transform.specs:
        raise ValueError("Checkpoint target specifications disagree")
    config = _config(identity["config"])
    model = BehaviorMLP(identity["input_dim"], transform.specs, config["hidden"], config["dropout"], transform,
                        query_dim=identity["query_dim"])
    model.load_state_dict(saved["model_state"], strict=True)
    model.eval()
    return model


def predict(path_or_model, x, present=True, batch_size=256, query=None):
    model = path_or_model if isinstance(path_or_model, BehaviorMLP) else load_checkpoint(path_or_model)
    x = _features(x)
    query = _query(query, len(x), len(model.specs), model.query_dim)
    if not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if not isinstance(present, bool):
        present = np.asarray(present)
        if present.shape not in ((len(x),), (len(x), 1)):
            raise ValueError("Profile presence must be one boolean per row")
    model.eval()
    parts = []
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            flags = present if isinstance(present, bool) else present[start:start + batch_size]
            outputs = model(torch.from_numpy(x[start:start + batch_size]), flags,
                            torch.from_numpy(query[start:start + batch_size]))
            parts.append(model.raw_predictions(outputs))
    return np.concatenate(parts)
