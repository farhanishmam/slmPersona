"""Behavioral model checks: held-out scaling, missingness, controls, and fitting."""
import json

import numpy as np
import pytest
import torch

from src.behavior_model import BehaviorMLP, TargetTransform, fit, load_checkpoint, predict


def cat(key="a", task="task1", n=2, score_type="binary"):
    return {"key": key, "qid": key, "column": key, "task": task,
            "kind": "categorical", "n_classes": n, "score_type": score_type}


def bounded(key="b", task="task2"):
    return {"key": key, "qid": key, "column": key, "task": task,
            "kind": "bounded", "minimum": 0.0, "maximum": 10.0, "score_type": "numeric"}


def test_transform_is_training_only_and_roundtrips_metadata():
    specs = [cat(), bounded(), {"key": "anchor", "task": "anchor_task", "kind": "unbounded"}]
    train = np.array([[1, 0, -10], [2, 10, 30], [1, np.nan, 20]], dtype=float)
    transform = TargetTransform.fit(train, specs)
    saved = json.dumps(transform.to_dict(), sort_keys=True)
    assert transform.records[2]["scale"] == 20
    validation = np.array([[2, 5, 1e100]], dtype=float)
    encoded = transform.encode(validation)
    assert np.isfinite(encoded).all()
    assert encoded[0, 1] == 0.5
    assert json.dumps(transform.to_dict(), sort_keys=True) == saved
    restored = TargetTransform.from_dict(json.loads(saved))
    np.testing.assert_equal(restored.encode(train), transform.encode(train))
    with pytest.raises(ValueError, match="categorical"):
        transform.encode([[3, 5, 10]])
    with pytest.raises(ValueError, match="Out-of-range"):
        transform.encode([[1, 11, 10]])


def test_loss_masks_missing_fields_and_weights_tasks_equally():
    # Two fields in task1 must not double its weight compared with task2.
    specs = [bounded("a", "task1"), bounded("b", "task1"), bounded("c", "task2")]
    model = BehaviorMLP(2, specs, hidden=8, dropout=0)
    outputs = torch.zeros((2, 3, 1), requires_grad=True)  # sigmoid = 0.5
    targets = torch.tensor([[0., 0., .5], [0., float("nan"), .5]])
    losses = model.loss(outputs, targets, return_per_person=True)
    torch.testing.assert_close(losses, torch.tensor([.25, .25]))
    altered = outputs.detach().clone()
    altered[1, 1, 0] = 100
    torch.testing.assert_close(model.loss(altered, targets), model.loss(outputs, targets))
    losses.mean().backward()
    assert torch.isfinite(outputs.grad).all()
    assert outputs.grad[1, 1, 0] == 0
    with pytest.raises(ValueError, match="observed"):
        model.loss(outputs, torch.full((2, 3), float("nan")))


def test_categorical_nan_mask_and_legal_class_mask():
    specs = [cat("a", n=2), cat("b", n=3)]
    model = BehaviorMLP(1, specs, hidden=8, dropout=0)
    logits = torch.tensor([[[0., 0., 100.], [0., 0., 0.]]], requires_grad=True)
    loss = model.loss(logits, torch.tensor([[0., float("nan")]]))
    assert float(loss.detach()) == pytest.approx(1.0)  # ln(2) / ln(2), illegal third class excluded.
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[0, 0, 2] == 0
    assert torch.count_nonzero(logits.grad[0, 1]) == 0


def test_predictions_use_ordinal_median_and_training_anchor_limits():
    specs = [cat("ord", n=3, score_type="ordinal"), cat("nom", n=3),
             {"key": "anchor", "task": "anchors", "kind": "unbounded"}]
    transform = TargetTransform.fit([[1, 1, -10], [3, 3, 10]], specs)
    model = BehaviorMLP(1, specs, hidden=8, dropout=0, transform=transform)
    outputs = torch.tensor([[[np.log(.4), np.log(.35), np.log(.25)],
                             [np.log(.4), np.log(.35), np.log(.25)], [100., 0., 0.]]], dtype=torch.float32)
    result = model.raw_predictions(outputs)
    np.testing.assert_allclose(result, [[2, 1, 10]])


def test_empty_support_erased_but_recipient_query_preserved():
    specs = [bounded()]
    transform = TargetTransform.fit([[0], [10]], specs)
    model = BehaviorMLP(2, specs, hidden=8, dropout=0, transform=transform, query_dim=1)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.decoder[0].weight[0, -1] = 1
        model.decoder[2].weight[0, 0] = 1
    a = np.array([[1., 2.], [3., 4.]], dtype=np.float32)
    query = np.array([[[1.]], [[2.]]], dtype=np.float32)
    predictions = predict(model, a, present=False, query=query)
    swapped = predict(model, a[::-1].copy(), present=False, query=query)
    np.testing.assert_array_equal(predictions, swapped)
    assert predictions[0, 0] != predictions[1, 0]
    np.testing.assert_array_equal(predictions[::-1], predict(model, a, present=False, query=query[::-1].copy()))
    with pytest.raises(ValueError, match="query"):
        predict(model, a, present=False)


def test_small_fit_reproducible_checkpoint_and_no_overwrite(tmp_path):
    x = np.linspace(-2, 2, 40, dtype=np.float32)[:, None]
    y = np.where(x < 0, 1, 2).astype(float)
    config = {"hidden": 16, "dropout": 0., "profile_dropout": 0.2, "max_epochs": 60,
              "patience": 15, "batch_size": 20, "learning_rate": 0.02,
              "weight_decay": 0., "threads": 1, "checkpoint_every": 10}
    train_index = np.arange(40) % 4 != 0
    val_index = ~train_index
    args = (x[train_index], y[train_index], x[val_index], y[val_index], [cat()], config)
    first = fit(*args, tmp_path / "first")
    second = fit(*args, tmp_path / "second")
    assert first["best_validation_loss"] < 0.2
    assert first["best_validation_loss"] == second["best_validation_loss"]
    assert first["best_epoch"] == second["best_epoch"]
    p = predict(first["checkpoint"], x)
    np.testing.assert_array_equal(p, predict(second["checkpoint"], x))
    assert np.mean(p == y) >= .95
    model = load_checkpoint(first["checkpoint"])
    empty = predict(model, x, present=False)
    np.testing.assert_array_equal(empty, np.repeat(empty[:1], len(x), axis=0))
    status = json.loads((tmp_path / "first" / "training_status.json").read_text())
    assert status["status"] == "complete"
    assert (tmp_path / "first" / "last.pt").is_file()
    with pytest.raises(ValueError, match="fresh directory"):
        fit(*args, tmp_path / "first")


def test_query_shape_contract_rejects_missing_validation_queries(tmp_path):
    x = np.ones((4, 2), dtype=np.float32)
    y = np.ones((4, 1))
    with pytest.raises(ValueError, match="query"):
        fit(x, y, x, y, [cat()], {"max_epochs": 1}, tmp_path / "bad", train_query=np.ones((4, 1, 2)))
    assert not (tmp_path / "bad").exists()
