"""Offline check for the full-batch route capture added to qwen35_m4_operator_trace."""

import importlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments"))


class FakeTopK(nn.Module):
    def forward(self, hidden_states, router_logits):
        rows = hidden_states.shape[0]
        ids = torch.arange(rows * 2, dtype=torch.int32).reshape(rows, 2) % 8
        return SimpleNamespace(topk_ids=ids, topk_weights=torch.ones(rows, 2))


class FakeMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.topk = FakeTopK()

    def forward(self, hidden_states):
        self.topk(hidden_states, None)
        return hidden_states


class FakeLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = FakeMLP()

    def forward(self, hidden_states):
        return self.mlp(hidden_states)


class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([FakeLayer(), FakeLayer()])

    def forward(self, hidden_states):
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        return hidden_states


class FakeWorker:
    def __init__(self):
        self.model_runner = SimpleNamespace(model=FakeModel())

    def forward_batch_generation(self, batch=None, forward_batch=None, is_verify=False):
        return SimpleNamespace(hidden=self.model_runner.model(torch.zeros(16, 4)))


class RouteCaptureTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.batch = SimpleNamespace(
            reqs=[SimpleNamespace(rid=f"m4-cohort-0-burst-{i}") for i in range(4)],
            seq_lens=torch.tensor([7, 7, 7, 7]),
        )
        self.verify = SimpleNamespace(draft_token_num=4)

    def tearDown(self):
        self.tmp.cleanup()
        for key in ("M4_NUMERIC_DUMP", "M4_TRACE_SCOPE", "M4_TRACE_FULL_BATCH"):
            os.environ.pop(key, None)

    def test_full_batch_dump(self):
        os.environ["M4_NUMERIC_DUMP"] = self.tmp.name
        os.environ["M4_TRACE_SCOPE"] = "route"
        os.environ["M4_TRACE_FULL_BATCH"] = "1"
        import qwen35_m4_operator_trace as trace
        importlib.reload(trace)

        with patch.object(torch.distributed, "get_rank", return_value=0):
            trace.trace_target_verify(FakeWorker(), self.batch, self.verify, lambda: FakeWorker().forward_batch_generation())

        files = sorted((Path(self.tmp.name) / "_route").glob("rank00-t*.full.pt"))
        self.assertEqual(len(files), 1)
        data = torch.load(files[0], weights_only=False)
        self.assertEqual(data["batch"], 4)
        self.assertEqual(data["rows"], 16)
        self.assertEqual(data["width"], 4)
        self.assertEqual(len(data["layers"]), 2)
        self.assertEqual(data["layers"][0][1].shape, (16, 2))
        self.assertTrue(data["layers"][0][0].endswith(".mlp.topk"))

    def test_default_route_path_still_slices_target(self):
        os.environ["M4_NUMERIC_DUMP"] = self.tmp.name
        os.environ["M4_TRACE_SCOPE"] = "route"
        import qwen35_m4_operator_trace as trace
        importlib.reload(trace)

        self.assertFalse(trace.FULL_BATCH)
        with patch.object(torch.distributed, "get_rank", return_value=0):
            trace.trace_target_verify(FakeWorker(), self.batch, self.verify, lambda: FakeWorker().forward_batch_generation())

        self.assertFalse((Path(self.tmp.name) / "_route").exists())


if __name__ == "__main__":
    unittest.main()
