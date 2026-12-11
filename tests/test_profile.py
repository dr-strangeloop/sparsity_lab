import pytest
import torch

from sparsity_lab.experiment import ExperimentConfig, ResearchNet
from sparsity_lab.stage_profile import profile_case, time_operation


def test_invalid_profile():
    with pytest.raises(ValueError):
        time_operation(torch.relu, None, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_component_profile():
    model = ResearchNet(ExperimentConfig(input_dim=8, hidden_dims=[16], sparsity=0.3)).cuda().eval()
    results = profile_case(model, torch.randn(4, 8, device="cuda"), repeats=5, blocks=2)
    assert {row["operation"] for row in results} == {
        "linear",
        "relu",
        "stable_topk",
        "gather_rows",
        "compact_bmm",
        "indices_values",
        "add_bias",
    }
    for row in results:
        assert row["graph"]["event_us"] > 0
        assert len(row["eager"]["wall_blocks_us"]) == 2
