# -*- coding: utf-8 -*-
"""DoRA 전용 테스트.  실행: pytest tests/test_dora.py -v

검증하는 불변조건
  1. magnitude m은 기존 가중치의 행(출력 뉴런)별 L2 norm으로 초기화된다
  2. 방향이 정규화되므로 적용 가중치의 행 norm은 항상 m과 같다 (B가 바뀌어도)
  3. m을 바꾸면 크기만 바뀌고 방향은 유지된다
  4. detach_norm은 forward 값을 바꾸지 않는다
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from conftest import *  # noqa


def _dora(seed=0, d_in=16, d_out=24, **kw):
    from adapters import DoRALinear
    torch.manual_seed(seed)
    return DoRALinear(nn.Linear(d_in, d_out, bias=False), rank=4, alpha=8.0, **kw)


class TestDoRA:
    def test_magnitude_init_is_row_norm(self):
        layer = _dora()
        assert layer.m.shape == (24,)
        assert torch.allclose(layer.m, layer.base.weight.norm(dim=1))

    def test_row_norm_equals_magnitude_after_update(self):
        """B가 바뀌어도 적용 가중치의 행 norm은 m이다 -> 크기는 m만 담당한다."""
        layer = _dora()
        with torch.no_grad():
            layer.B.normal_()
            layer.m.mul_(torch.linspace(0.5, 2.0, 24))
        assert torch.allclose(layer.effective_weight().norm(dim=1), layer.m, atol=1e-5)

    def test_scaling_m_keeps_direction(self):
        """m을 2배로 바꾸면 방향은 같고 크기만 2배가 된다."""
        layer = _dora()
        with torch.no_grad():
            layer.B.normal_()
            before = layer.effective_weight().clone()
            layer.m.mul_(2.0)
        after = layer.effective_weight()
        assert torch.allclose(after, 2.0 * before, atol=1e-5)
        assert torch.allclose(F.cosine_similarity(after, before, dim=1), torch.ones(24), atol=1e-5)

    def test_magnitude_receives_gradient_and_base_frozen(self):
        layer = _dora()
        layer(torch.randn(5, 16)).pow(2).sum().backward()
        assert layer.m.grad is not None and layer.m.grad.abs().sum() > 0
        assert layer.base.weight.grad is None

    def test_detach_norm_same_forward(self):
        a, b = _dora(detach_norm=False), _dora(detach_norm=True)
        with torch.no_grad():
            torch.manual_seed(3); a.B.normal_()
            b.B.copy_(a.B)
        x = torch.randn(4, 16)
        assert torch.allclose(a(x), b(x), atol=1e-6)

    def test_detach_norm_changes_direction_gradient(self):
        """norm을 상수로 취급하면 B의 gradient가 달라진다 (forward는 동일)."""
        a, b = _dora(detach_norm=False), _dora(detach_norm=True)
        with torch.no_grad():
            torch.manual_seed(3); a.B.normal_()
            b.B.copy_(a.B)
        x = torch.randn(4, 16)
        for layer in (a, b):
            layer(x).pow(2).sum().backward()
        assert not torch.allclose(a.B.grad, b.B.grad)
