"""
LoRA (Low-Rank Adaptation) Linear.

기존 Linear 가중치 W는 동결하고, 두 개의 작은 행렬 A, B만 학습합니다.

    y = x W^T + b + s * x A^T B^T        s = alpha / rank
    A: (rank, in_features)   작은 난수로 초기화
    B: (out_features, rank)  0으로 초기화  -> 주입 직후 출력이 기존 Linear와 같다

학습 파라미터 수: rank * (in_features + out_features)
"""
import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 4, alpha: float = 8.0):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LoRALinear는 nn.Linear만 감쌀 수 있습니다: {type(base).__name__}")
        if rank <= 0:
            raise ValueError(f"rank는 1 이상이어야 합니다: {rank}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False

        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        device, dtype = base.weight.device, base.weight.dtype
        self.A = nn.Parameter(torch.empty(rank, self.in_features, device=device, dtype=dtype))
        self.B = nn.Parameter(torch.zeros(self.out_features, rank, device=device, dtype=dtype))
        # nn.Linear의 기본 초기화와 같은 방식. B가 0이므로 초기 변화량 BA는 0이다.
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def delta_weight(self) -> torch.Tensor:
        """학습한 변화량 s * B A  (out_features, in_features)"""
        return self.scaling * (self.B @ self.A)

    def effective_weight(self) -> torch.Tensor:
        """실제로 적용되는 가중치 W + s * B A"""
        return self.base.weight + self.delta_weight()

    def forward(self, x):
        # W + sBA를 만들지 않고 저차원 경로를 따로 계산해 더한다 (rank << d일 때 연산이 적다)
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scaling

    def extra_repr(self):
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"rank={self.rank}, alpha={self.alpha}")
