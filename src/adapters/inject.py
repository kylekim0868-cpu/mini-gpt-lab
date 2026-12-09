"""
Adapter 주입과 학습 방식별 모델 준비.

prepare_model(model, mode)로 비교 실험의 모든 학습 방식을 만듭니다.

    mode        학습 대상 (분류 Head와 final_norm은 모든 mode에서 학습)
    head_only   Head + final_norm
    day8        + 마지막 TransformerBlock 전체   (기존 prepare_for_classification과 동일)
    full        모델 전체 (Embedding 포함)
    lora        + LoRA A, B   (blocks="all" 또는 "last"의 W_query, W_value)
    dora        + DoRA A, B, m

순서가 중요합니다: 전체 동결 -> Head 교체 -> final_norm 해제 -> (mode별 해제 또는 Adapter 주입).
Adapter를 동결보다 먼저 주입하면 A, B, m까지 동결됩니다.
"""
import torch
import torch.nn as nn

from .lora import LoRALinear
from .dora import DoRALinear

ADAPTERS = {"lora": LoRALinear, "dora": DoRALinear}
MODES = ("head_only", "day8", "full", *ADAPTERS)
DEFAULT_TARGETS = ("W_query", "W_value")


def _select_blocks(model, blocks):
    trf_blocks = list(model.trf_blocks)
    if blocks == "all":
        return trf_blocks
    if blocks == "last":
        return trf_blocks[-1:]
    raise ValueError(f'blocks는 "all" 또는 "last"여야 합니다: {blocks!r}')


def inject_adapters(model, method, rank=4, alpha=8.0, targets=DEFAULT_TARGETS,
                    blocks="all", **adapter_kwargs):
    """TransformerBlock.att의 target Linear를 Adapter로 교체합니다.

    기존 Linear의 가중치는 Adapter 안에서 동결되고, 새 Adapter 파라미터만 학습 가능합니다.
    반환: 교체한 모듈 이름 리스트 (예: ["trf_blocks.1.att.W_query", ...])
    """
    if method not in ADAPTERS:
        raise ValueError(f"method는 {list(ADAPTERS)} 중 하나여야 합니다: {method!r}")
    adapter_cls = ADAPTERS[method]
    block_index = {id(b): i for i, b in enumerate(model.trf_blocks)}

    replaced = []
    for block in _select_blocks(model, blocks):
        for name in targets:
            layer = getattr(block.att, name)
            if isinstance(layer, LoRALinear):
                raise RuntimeError(f"이미 Adapter가 적용된 계층입니다: att.{name}")
            setattr(block.att, name, adapter_cls(layer, rank=rank, alpha=alpha, **adapter_kwargs))
            replaced.append(f"trf_blocks.{block_index[id(block)]}.att.{name}")
    return replaced


def prepare_model(model, mode, num_classes=2, blocks="all", rank=4, alpha=8.0,
                  targets=DEFAULT_TARGETS, head_seed=123, **adapter_kwargs):
    """사전 학습한 GPTModel을 mode에 맞는 분류 모델로 바꿉니다.

    head_seed: Head 초기화 직전에 torch.manual_seed로 고정합니다.
               기존 prepare_for_classification은 123을 사용합니다. None이면 고정하지 않습니다.
               이후의 RNG 소비(Adapter A 초기화, DataLoader shuffle)도 이 seed에서 이어집니다.
    """
    if mode not in MODES:
        raise ValueError(f"mode는 {list(MODES)} 중 하나여야 합니다: {mode!r}")

    # 1) 전체 동결
    for p in model.parameters():
        p.requires_grad = False

    # 2) 분류 Head 교체 (새 Linear는 학습 가능)
    if head_seed is not None:
        torch.manual_seed(head_seed)
    model.out_head = nn.Linear(model.out_head.in_features, num_classes)
    model.out_head.to(model.tok_emb.weight.device)

    # 3) final_norm 해제
    for p in model.final_norm.parameters():
        p.requires_grad = True

    # 4) mode별 학습 범위
    if mode == "day8":
        for p in model.trf_blocks[-1].parameters():
            p.requires_grad = True
    elif mode == "full":
        for p in model.parameters():
            p.requires_grad = True
    elif mode in ADAPTERS:
        inject_adapters(model, mode, rank=rank, alpha=alpha, targets=targets, blocks=blocks,
                        **adapter_kwargs)
    return model


def adapter_modules(model):
    """모델 안의 Adapter 모듈을 (이름, 모듈) 리스트로 반환합니다."""
    return [(n, m) for n, m in model.named_modules() if isinstance(m, LoRALinear)]


def count_trainable(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_total(model) -> int:
    return sum(p.numel() for p in model.parameters())


def trainable_state_dict(model) -> dict:
    """학습한 파라미터만 담은 state_dict. Adapter checkpoint 크기 비교에 사용합니다."""
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
