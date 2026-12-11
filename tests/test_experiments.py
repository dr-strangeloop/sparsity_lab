import copy

import pytest
import torch

from sparsity_lab.experiment import ExperimentConfig, ResearchNet
from sparsity_lab.study import compact_inputs, train_one, training_step


def test_select_from_training_only():
    x = torch.tensor([[0.0, 4, 2, 0], [0.0, 2, 2, 2], [0.0, 0, 2, 4]])
    val = torch.tensor([[100.0, 1, 400, 6]])
    data = x, torch.arange(3), val, torch.tensor([0])
    compact, columns = compact_inputs(data, 2)
    assert columns == [1, 3]
    assert compact[0].tolist() == [[4, 0], [2, 2], [0, 4]]
    assert compact[2].tolist() == [[1, 6]]
    assert compact_inputs(data, 1)[1] == [1]
    assert compact_inputs(data, 4)[0] is data
    with pytest.raises(ValueError):
        compact_inputs(data, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph")
@pytest.mark.parametrize("fraction", [1.0, 0.3])
def test_captured_fused_adam_matches_eager(fraction):
    torch.manual_seed(6)
    cfg = ExperimentConfig(
        input_dim=8, hidden_dims=[16], dropout=0.0, batch_size=4, sparsity=fraction, train_graph=True
    )
    x = torch.randn(22, 8, device="cuda")
    y = torch.arange(22, device="cuda") % 10
    model = ResearchNet(cfg).cuda()
    other = copy.deepcopy(model)
    other.config.train_graph = False
    opts = [
        torch.optim.Adam(m.parameters(), lr=torch.tensor(0.001, device="cuda"), fused=True, capturable=True)
        for m in (model, other)
    ]
    steps = [
        training_step(m, opt, torch.nn.CrossEntropyLoss(), x, y, m.config)
        for m, opt in zip((model, other), opts, strict=True)
    ]
    for epoch in range(3):
        for opt in opts:
            opt.param_groups[0]["lr"].fill_(0.001 / (epoch + 1))
        for idx in torch.randperm(22, device="cuda").split(4):
            torch.testing.assert_close(steps[0](idx), steps[1](idx), rtol=1e-5, atol=1e-6)
        for a, b in zip(model.state_dict().values(), other.state_dict().values(), strict=True):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph")
@pytest.mark.parametrize("size", [8, 22, 32])
def test_training_protocol(size):
    torch.manual_seed(2)
    data = (
        torch.randn(size, 8, device="cuda"),
        torch.arange(size, device="cuda") % 10,
        torch.randn(8, 8, device="cuda"),
        torch.arange(8, device="cuda"),
    )
    cfg = ExperimentConfig(
        input_dim=8, hidden_dims=[16], epochs=3, batch_size=4, dropout=0, fused_adam=True, sparsity=0.3
    )
    eager, a = train_one("toy", data, cfg, "cuda")
    other = copy.deepcopy(cfg)
    other.train_graph = True
    captured, b = train_one("toy", data, other, "cuda")
    assert a["curve"] == b["curve"]
    for key, value in eager.state_dict().items():
        torch.testing.assert_close(value, captured.state_dict()[key], rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph")
def test_captured_dropout_resamples_reproducibly():
    def trial():
        torch.manual_seed(8)
        cfg = ExperimentConfig(input_dim=16, hidden_dims=[64], batch_size=32, train_graph=True, dropout=0.4)
        model = ResearchNet(cfg).cuda()
        x = torch.randn(32, 16, device="cuda")
        idx = torch.arange(32, device="cuda")
        opt = torch.optim.Adam(
            model.parameters(), lr=torch.tensor(0.0, device="cuda"), capturable=True, fused=True
        )
        step = training_step(model, opt, torch.nn.CrossEntropyLoss(), x, idx % 10, cfg)
        return [step(idx).item() for _ in range(10)][3:]

    losses = trial()
    assert len(set(losses)) == len(losses)
    assert losses == trial()
