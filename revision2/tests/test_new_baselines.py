import ast
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from experiments.revision_job import baseline_epoch, method_protocol
from src.trainers.smkd import smkd_threshold


def config(method="switokd", dataset="burgers"):
    return dict(method=method, dataset=dataset, epochs=2000, teacher_index=1,
                switokd_alpha=.5, switokd_beta=.5, switokd_temperature=1.,
                smkd_eta=2., smkd_b2=-8., smkd_label_eps=.1)


class BaselineTests(unittest.TestCase):
    def test_expert_mode_freezes_teacher_and_uses_explicit_half_weight(self):
        teacher, student = nn.Linear(1, 1, bias=False), nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            teacher.weight.fill_(-.1)
            student.weight.fill_(1.)
        optimizers = [torch.optim.SGD(model.parameters(), lr=.1) for model in (teacher, student)]
        loader = DataLoader(TensorDataset(torch.ones(1, 1), torch.zeros(1, 1)), batch_size=1)
        losses, gate = baseline_epoch([teacher, student], optimizers, loader, "operator", config(), 1, torch.device("cpu"))
        self.assertAlmostEqual(teacher.weight.item(), -.1, places=6)
        # Gradient is 2*(1-0) + 0.5*2*(1-(-0.1)) = 3.1.
        self.assertAlmostEqual(student.weight.item(), .69, places=6)
        self.assertEqual(losses[0], 0.)
        self.assertEqual(gate["expert_mode_ratio"], 1.)

    def test_classification_coefficients_and_canonical_branch_order(self):
        teacher, student, opt_t, opt_s = object(), object(), object(), object()
        returned = (student, teacher, {}, {}, 1.2, 2.4, {"expert_mode_ratio": 0.})
        with patch("experiments.revision_job.switokd_image", return_value=returned) as call:
            losses, _ = baseline_epoch([teacher, student], [opt_t, opt_s], [None], "classification",
                                       config(dataset="cifar10"), 1, torch.device("cpu"))
        self.assertEqual(call.call_args.args[:4], (student, teacher, opt_s, opt_t))
        self.assertEqual(call.call_args.kwargs, dict(temperature=1., alpha=.5, beta=.5))
        self.assertEqual(losses, [2.4, 1.2])

    def test_reject_silent_coefficient_changes(self):
        with self.assertRaises(ValueError):
            method_protocol({**config(), "switokd_alpha": 1.}, "operator")
        with self.assertRaises(ValueError):
            method_protocol(config("smkd_p"), "operator")

    def test_smkd_uses_original_zero_based_schedule(self):
        returned = (None, None, {}, {}, .1, .2, {"chi": 1., "selected_ratio1": .2, "selected_ratio2": .3})
        with patch("experiments.revision_job.smkd_image", return_value=returned) as call:
            baseline_epoch([None, None], [None, None], [None], "classification",
                           config("smkd_p", "cifar100"), 1, torch.device("cpu"))
        self.assertEqual(call.call_args.kwargs, dict(epoch=0, total_epochs=2000, num_classes=100,
                                                   eta=2., b2=-8., label_eps=.1))
        self.assertGreater(smkd_threshold(0, 2000, 100), smkd_threshold(1000, 2000, 100))
        self.assertGreater(smkd_threshold(1000, 2000, 100), smkd_threshold(1999, 2000, 100))

    def test_core_initialization_evaluation_and_checkpoint_code_preserved(self):
        import hashlib
        import json
        root = Path(__file__).resolve().parents[1]
        expected = json.loads((root / "source_provenance.json").read_text())["core_function_ast_sha256"]
        tree = ast.parse((root / "experiments/revision_job.py").read_text())
        functions = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        for name, value in expected.items():
            actual = hashlib.sha256(ast.dump(functions[name], include_attributes=False).encode()).hexdigest()
            self.assertEqual(actual, value, name)


if __name__ == "__main__":
    unittest.main()
