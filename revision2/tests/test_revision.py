from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from src.datasets.time_series import TSDataset
from src.trainers.revision import routing, routed_losses
from experiments.revision_job import initialize


class RevisionProtocolTests(unittest.TestCase):
    def test_operator_ties_zeros_and_symmetry(self):
        a = torch.tensor([2., 1., 1., 0., 1., 0., 1.])
        b = torch.tensor([-1., -2., -1., 1., 0., 0., 2.])
        y = torch.zeros_like(a)
        im1, im2, sup, extras = routing("operator", a, b, y)
        self.assertEqual(im1.tolist(), [True, False, False, False, True, False, False])
        self.assertEqual(im2.tolist(), [False, True, False, True, False, False, False])
        self.assertEqual(sup.tolist(), [False, False, False, False, False, True, True])
        reverse1, reverse2, reverse_sup, _ = routing("operator", b, a, y)
        torch.testing.assert_close(im1, reverse2)
        torch.testing.assert_close(im2, reverse1)
        torch.testing.assert_close(sup, reverse_sup)
        self.assertEqual(extras["opposite_equal"].sum().item(), 1)

    def test_separate_reductions_and_detached_reweighting(self):
        a = torch.tensor([2., 1., 1., .4], dtype=torch.float64, requires_grad=True)
        b = torch.tensor([-1., -2., -1., .6], dtype=torch.float64, requires_grad=True)
        target = torch.zeros_like(a)
        losses, (im1, im2, sup, _) = routed_losses("operator", "ssml", [a, b], target)
        for index, mask in enumerate((im1, im2)):
            own, peer = (a, b) if index == 0 else (b, a)
            value = own.detach().clone().requires_grad_(True)
            weights = (1 - peer[mask].detach() / own[mask].detach())
            weighted = (weights * value[mask].square()).mean() + value[sup].square().mean()
            expected, = torch.autograd.grad(weighted, value)
            observed, = torch.autograd.grad(losses[index], own, retain_graph=True)
            torch.testing.assert_close(observed, expected)
        masked, _ = routed_losses("operator", "masked-supervised", [a, b], target)
        self.assertAlmostEqual(masked[0].item(), 4. + .16)
        self.assertEqual(torch.autograd.grad(masked[0], a)[0][2].item(), 0.)

    def test_scaler_never_fits_validation(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "weather.csv"
            values = np.arange(1000, dtype=float)
            values[600:] += 100000
            pd.DataFrame({"v": values}).to_csv(path, index=False)
            train = TSDataset(str(path), "train", seq_len=10, pred_len=2)
            val = TSDataset(str(path), "val", seq_len=10, pred_len=2)
            self.assertEqual(train.train_end, 600)
            self.assertEqual(train.scaler_mean[0], 299.5)
            np.testing.assert_array_equal(train.scaler_mean, val.scaler_mean)
            standard = TSDataset(str(path), "val", seq_len=10, pred_len=2, protocol="standard")
            self.assertEqual(standard.interval[0] + standard.seq_len, 700)

    def test_initial_states_match_methods_and_vary_seeds(self):
        base = {"seed": 0, "dataset": "burgers", "models": ["FNO"]}
        metadata = {"resolution": 8}
        _, one = initialize(base, metadata, torch.device("cpu"))
        _, pair = initialize({**base, "models": ["FNO", "DeepONet"]}, metadata, torch.device("cpu"))
        _, other = initialize({**base, "seed": 1}, metadata, torch.device("cpu"))
        self.assertEqual(one[0]["initial_state_sha256"], pair[0]["initial_state_sha256"])
        self.assertNotEqual(one[0]["initial_state_sha256"], other[0]["initial_state_sha256"])


if __name__ == "__main__":
    unittest.main()
