"""Unit test cho mô hình MLP (TF-IDF), Sparse DataLoader và danh sách mô hình ML."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

from src.models.ml_models import THRESHOLD_GRID, get_all_tfidf_models, tune_per_label_thresholds
from src.models.mlp import (
    TFIDFMLPClassifier,
    compute_pos_weights,
    load_mlp_checkpoint,
    make_sparse_dataloader,
    predict_mlp_probs,
    save_mlp_checkpoint,
)


class TestModels(unittest.TestCase):
    def test_get_all_tfidf_models_keys(self) -> None:
        models = get_all_tfidf_models()
        self.assertEqual(
            set(models.keys()),
            {"linear_svm", "logistic_regression", "multinomial_nb"},
        )

    def test_threshold_grid_and_tiebreak_near_half(self) -> None:
        self.assertEqual(len(THRESHOLD_GRID), 81)
        self.assertAlmostEqual(float(THRESHOLD_GRID[0]), 0.05, places=4)
        self.assertAlmostEqual(float(THRESHOLD_GRID[-1]), 0.85, places=4)
        y_true = np.array([[1], [0], [0]])
        y_prob = np.array([[0.80], [0.10], [0.10]], dtype=np.float32)
        best = tune_per_label_thresholds(y_true, y_prob)
        self.assertAlmostEqual(float(best[0]), 0.5, places=4)

    def test_mlp_forward_shapes_and_eval_mode(self) -> None:
        model = TFIDFMLPClassifier(
            input_dim=32,
            num_classes=5,
            hidden_dims=(16, 8),
            dropout=0.3,
            input_dropout=0.1,
        )
        self.assertEqual(model.hidden_dims, (16, 8))
        model.eval()
        x = torch.randn(4, 32, dtype=torch.float32)
        logits = model(x)
        self.assertEqual(logits.shape, (4, 5))
        self.assertTrue(torch.isfinite(logits).all())

    def test_mlp_checkpoint_roundtrip_and_pos_weights(self) -> None:
        y = np.array([[1, 0, 0], [1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        pw_sqrt = compute_pos_weights(y, max_weight=3.5, mode="sqrt")
        pw_lin = compute_pos_weights(y, max_weight=3.5, mode="linear")
        self.assertEqual(pw_sqrt.shape, (3,))
        self.assertGreater(float(pw_lin[1]), float(pw_sqrt[1]))

        model = TFIDFMLPClassifier(
            input_dim=20,
            num_classes=3,
            hidden_dims=(12, 6),
            dropout=0.25,
            input_dropout=0.1,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "mlp.pt"
            save_mlp_checkpoint(model, thresholds=[0.5, 0.4, 0.45], path=ckpt_path)
            bundle = load_mlp_checkpoint(ckpt_path, device="cpu")
            self.assertEqual(bundle["input_dim"], 20)
            self.assertEqual(bundle["hidden_dims"], (12, 6))
            self.assertEqual(bundle["thresholds"], [0.5, 0.4, 0.45])

    def test_sparse_dataloader_batching_and_order(self) -> None:
        rng = np.random.default_rng(42)
        x_dense = rng.random((7, 16), dtype=np.float32)
        x_sparse = sparse.csr_matrix(x_dense)
        y = np.eye(7, 3, dtype=np.float32)

        train_loader = make_sparse_dataloader(
            x_sparse,
            labels=y,
            batch_size=3,
            shuffle=True,
            seed=42,
        )
        batches_seen = list(train_loader)
        # 7 % 3 == 1 -> drop_last=True avoids size-1 BatchNorm batch
        self.assertEqual(sum(xb.size(0) for xb, _ in batches_seen), 6)
        for xb, yb in batches_seen:
            self.assertEqual(xb.size(1), 16)
            self.assertEqual(xb.size(0), yb.size(0))

        eval_loader = make_sparse_dataloader(
            x_sparse,
            labels=None,
            batch_size=3,
            shuffle=False,
        )
        eval_batches = list(eval_loader)
        self.assertEqual(sum(b[0].size(0) for b in eval_batches), 7)
        self.assertTrue(np.allclose(eval_batches[0][0].numpy(), x_dense[:3]))

        model = TFIDFMLPClassifier(input_dim=16, num_classes=3, hidden_dims=(8,), dropout=0.2, input_dropout=0.0)
        probs = predict_mlp_probs(model, eval_loader, device="cpu")
        self.assertEqual(probs.shape, (7, 3))
        self.assertTrue(np.isfinite(probs).all())


if __name__ == "__main__":
    unittest.main()
