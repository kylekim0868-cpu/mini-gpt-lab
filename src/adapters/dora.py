"""
DoRA (Weight-Decomposed Low-Rank Adaptation) Linear.

가중치를 크기(magnitude)와 방향(direction)으로 나누어 학습합니다.

    W' = W + s * B A                      LoRA와 같은 저차원 변화량 (방향 조정)
    V  = W' / ||W'||                      행(출력 뉴런)마다 L2 norm으로 나눈 방향
    y  = x (m * V)^T + b                  m: 행마다 학습하는 크기 (out_features,)

PyTorch Linear 가중치는 (out_features, in_features)이므로 norm은 dim=1(행)로 계산합니다.
m을 ||W||로 초기화하고 B를 0으로 두면 주입 직후 출력이 기존 Linear와 같습니다.

학습 파라미터 수: rank * (in_features + out_features) + out_features

detach_norm=True이면 ||W'||를 상수로 취급해 역전파합니다 (DoRA 논문 4.3의 메모리 절감 기법).
forward 값은 같고 gradient만 달라집니다.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .lora import LoRALinear


class DoRALinear(LoRALinear):
    def __init__(self, base: nn.Linear, rank: int = 4, alpha: float = 8.0,
                 detach_norm: bool = False):
        super().__init__(base, rank=rank, alpha=alpha)
        self.detach_norm = detach_norm
        with torch.no_grad():
            m = base.weight.norm(p=2, dim=1)
        self.m = nn.Parameter(m.clone())

    def _weight_norm(self, weight: torch.Tensor) -> torch.Tensor:
        norm = weight.norm(p=2, dim=1, keepdim=True)          # (out, 1)
        return norm.detach() if self.detach_norm else norm

    def effective_weight(self) -> torch.Tensor:
        """실제로 적용되는 가중치 m * (W + sBA) / ||W + sBA||"""
        weight = self.base.weight + self.delta_weight()
        return self.m.unsqueeze(1) * weight / self._weight_norm(weight)

    def forward(self, x):
        # 방향 정규화를 위해 전체 가중치 W'를 매번 만든다. LoRA보다 연산과 메모리가 더 든다.
        return F.linear(x, self.effective_weight(), self.base.bias)

    def extra_repr(self):
        return super().extra_repr() + f", detach_norm={self.detach_norm}"
