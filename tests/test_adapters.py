# -*- coding: utf-8 -*-
"""LoRA · DoRA 공통 Adapter 테스트.  실행: pytest tests/test_adapters.py -v

검증하는 불변조건 (lora, dora 모두)
  1. 주입 직후 출력이 기존 Linear / GPTModel과 같다 (B = 0, m = ||W||)
  2. 기존 가중치 W는 동결되고 Adapter 파라미터만 학습된다
  3. 학습 파라미터 수가 이론값과 같다
  4. blocks="last"/"all"이 주입 범위를 정확히 정한다
  5. prepare_model은 동결 후 주입하므로 Adapter가 학습 가능하다
  6. prepare_model(mode="day8")은 기존 prepare_for_classification과 같은 모델을 만든다
"""
import copy

import pytest
import torch
import torch.nn as nn
from conftest import *  # noqa

METHODS = ["lora", "dora"]


def _adapter(method, base, rank=4, alpha=8.0):
    from adapters import ADAPTERS
    return ADAPTERS[method](base, rank=rank, alpha=alpha)


def _gpt(seed=0, cfg=None):
    from model import GPTModel
    torch.manual_seed(seed)
    m = GPTModel(cfg or GPT_CONFIG_TEST)
    m.eval()
    return m


def _expected_adapter_params(method, d_in, d_out, rank):
    n = rank * (d_in + d_out)
    return n + d_out if method == "dora" else n


@pytest.mark.parametrize("method", METHODS)
class TestAdapterLinear:
    def test_initial_output_equals_base(self, method):
        """주입 직후에는 변화량이 0이므로 기존 Linear와 출력이 같아야 한다."""
        torch.manual_seed(0)
        base = nn.Linear(32, 32, bias=False)
        x = torch.randn(2, 5, 32)
        expected = base(x)
        assert torch.allclose(_adapter(method, base)(x), expected, atol=1e-6)

    def test_initial_output_equals_base_with_bias(self, method):
        torch.manual_seed(0)
        base = nn.Linear(16, 24, bias=True)
        x = torch.randn(3, 16)
        expected = base(x)
        assert torch.allclose(_adapter(method, base)(x), expected, atol=1e-6)

    def test_base_frozen_adapter_trainable(self, method):
        layer = _adapter(method, nn.Linear(32, 32, bias=False))
        assert not layer.base.weight.requires_grad
        trainable = {n for n, p in layer.named_parameters() if p.requires_grad}
        assert trainable == ({"A", "B", "m"} if method == "dora" else {"A", "B"})

    def test_param_count(self, method):
        layer = _adapter(method, nn.Linear(16, 24, bias=False), rank=3)
        n = sum(p.numel() for p in layer.parameters() if p.requires_grad)
        assert n == _expected_adapter_params(method, 16, 24, 3)

    def test_shapes_and_b_zero_init(self, method):
        layer = _adapter(method, nn.Linear(16, 24, bias=False), rank=3)
        assert layer.A.shape == (3, 16) and layer.B.shape == (24, 3)
        assert torch.count_nonzero(layer.B) == 0
        assert torch.count_nonzero(layer.A) > 0, "A까지 0이면 B의 gradient도 0이 되어 학습되지 않습니다."

    def test_gradients_reach_adapter_only(self, method):
        """역전파 후 W에는 gradient가 없고 B(와 DoRA의 m)에는 gradient가 생겨야 한다."""
        torch.manual_seed(0)
        layer = _adapter(method, nn.Linear(32, 32, bias=False))
        layer(torch.randn(4, 32)).pow(2).sum().backward()
        assert layer.base.weight.grad is None
        assert layer.A.grad is not None   # B=0이므로 첫 step의 A gradient는 0일 수 있다
        assert layer.B.grad is not None and layer.B.grad.abs().sum() > 0
        if method == "dora":
            assert layer.m.grad is not None and layer.m.grad.abs().sum() > 0

    def test_forward_matches_effective_weight(self, method):
        """B를 바꾼 뒤에도 forward가 effective_weight로 계산한 Linear와 같아야 한다."""
        torch.manual_seed(0)
        base = nn.Linear(16, 16, bias=True)
        layer = _adapter(method, base)
        with torch.no_grad():
            layer.B.normal_()
        x = torch.randn(5, 16)
        expected = x @ layer.effective_weight().T + base.bias
        assert torch.allclose(layer(x), expected, atol=1e-5)


class TestLoRAScaling:
    def test_delta_uses_alpha_over_rank(self):
        """LoRA 출력 = base(x) + (alpha / rank) * x A^T B^T"""
        from adapters import LoRALinear
        torch.manual_seed(0)
        base = nn.Linear(8, 8, bias=False)
        layer = LoRALinear(base, rank=2, alpha=6.0)
        with torch.no_grad():
            layer.B.normal_()
        x = torch.randn(3, 8)
        manual = base(x) + 3.0 * (x @ layer.A.T @ layer.B.T)
        assert layer.scaling == 3.0
        assert torch.allclose(layer(x), manual, atol=1e-5)


@pytest.mark.parametrize("method", METHODS)
class TestInject:
    def test_model_output_unchanged(self, method):
        """GPTModel 전체에 주입해도 초기 logits가 같아야 한다."""
        from adapters import inject_adapters
        model = _gpt()
        idx = torch.randint(0, 200, (2, 10))
        with torch.no_grad():
            before = model(idx)
            inject_adapters(model, method, rank=4, alpha=8.0)
            after = model(idx)
        assert torch.allclose(before, after, atol=1e-5)

    @pytest.mark.parametrize("blocks,expected", [("all", [0, 1]), ("last", [1])])
    def test_blocks_scope(self, method, blocks, expected):
        from adapters import inject_adapters, adapter_modules
        model = _gpt()
        replaced = inject_adapters(model, method, blocks=blocks)
        assert replaced == [f"trf_blocks.{i}.att.{n}" for i in expected
                            for n in ("W_query", "W_value")]
        assert [n for n, _ in adapter_modules(model)] == replaced
        for blk in model.trf_blocks:   # Key는 대상이 아니다
            assert isinstance(blk.att.W_key, nn.Linear)

    def test_double_injection_raises(self, method):
        from adapters import inject_adapters
        model = _gpt()
        inject_adapters(model, method)
        with pytest.raises(RuntimeError):
            inject_adapters(model, method)

    def test_prepare_model_trainable_set(self, method):
        """동결 후 주입: Adapter, final_norm, Head만 학습 가능해야 한다."""
        from adapters import prepare_model, count_trainable
        model = prepare_model(_gpt(), method, blocks="all", rank=4, alpha=8.0)
        names = [n for n, p in model.named_parameters() if p.requires_grad]
        allowed = (".A", ".B", ".m", "final_norm.", "out_head.")
        assert names and all(n.startswith("final_norm.") or n.startswith("out_head.")
                             or n.endswith(allowed) for n in names), names
        assert not any(n.endswith("base.weight") for n in names)

        emb, layers = GPT_CONFIG_TEST["emb_dim"], GPT_CONFIG_TEST["n_layers"]
        adapter = layers * 2 * _expected_adapter_params(method, emb, emb, 4)
        head_and_norm = (emb * 2 + 2) + 2 * emb
        assert count_trainable(model) == adapter + head_and_norm

    def test_training_step_reduces_loss(self, method):
        """Adapter만으로도 고정 batch의 loss가 줄어야 한다."""
        from adapters import prepare_model
        from finetune import calc_loss_batch
        model = prepare_model(_gpt(), method, rank=4, alpha=8.0)
        model.train()
        torch.manual_seed(1)
        x, y = torch.randint(1, 200, (8, 12)), torch.randint(0, 2, (8,))
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
        first = calc_loss_batch(x, y, model, "cpu").item()
        for _ in range(20):
            opt.zero_grad()
            calc_loss_batch(x, y, model, "cpu").backward()
            opt.step()
        assert calc_loss_batch(x, y, model, "cpu").item() < first


class TestPrepareModelModes:
    def test_day8_matches_prepare_for_classification(self):
        """mode="day8"은 기존 Day 8 함수와 학습 대상·출력이 같아야 한다 (baseline 재현 근거)."""
        from adapters import prepare_model
        from finetune import prepare_for_classification
        a = _gpt()
        b = copy.deepcopy(a)
        a = prepare_for_classification(a, num_classes=2)
        b = prepare_model(b, "day8", num_classes=2, head_seed=123)
        names = lambda m: [n for n, p in m.named_parameters() if p.requires_grad]
        assert names(a) == names(b)
        idx = torch.randint(0, 200, (3, 9))
        with torch.no_grad():
            assert torch.equal(a(idx), b(idx))

    def test_head_only(self):
        from adapters import prepare_model, count_trainable
        emb = GPT_CONFIG_TEST["emb_dim"]
        model = prepare_model(_gpt(), "head_only")
        assert count_trainable(model) == (emb * 2 + 2) + 2 * emb

    def test_full_trains_everything(self):
        from adapters import prepare_model, count_trainable, count_total
        model = prepare_model(_gpt(), "full")
        assert count_trainable(model) == count_total(model)
        assert model.out_head.out_features == 2

    def test_same_head_across_modes(self):
        """같은 head_seed면 모든 mode에서 분류 Head 초기값이 같아야 공정한 비교가 된다."""
        from adapters import prepare_model, MODES
        heads = [prepare_model(_gpt(), mode, head_seed=7).out_head.weight for mode in MODES]
        assert all(torch.equal(heads[0], h) for h in heads[1:])

    def test_invalid_mode_and_blocks(self):
        from adapters import prepare_model
        with pytest.raises(ValueError):
            prepare_model(_gpt(), "qlora")
        with pytest.raises(ValueError):
            prepare_model(_gpt(), "lora", blocks="first")

    def test_trainable_state_dict_is_small(self):
        from adapters import prepare_model, trainable_state_dict, count_trainable
        model = prepare_model(_gpt(), "lora")
        sd = trainable_state_dict(model)
        assert sum(t.numel() for t in sd.values()) == count_trainable(model)
        assert all(not k.endswith("base.weight") and "tok_emb" not in k for k in sd)
