"""
PEFT Adapter 모듈.  Full Fine-tuning · LoRA · DoRA 비교 실험용.

기존 attention.py, model.py, finetune.py는 수정하지 않습니다.
MultiHeadAttention의 W_query, W_value 속성을 Adapter로 교체해 적용합니다.
"""
from .lora import LoRALinear
from .dora import DoRALinear
from .inject import (ADAPTERS, MODES, inject_adapters, prepare_model, count_trainable,
                     count_total, trainable_state_dict, adapter_modules)

__all__ = ["LoRALinear", "DoRALinear", "ADAPTERS", "MODES", "inject_adapters",
           "prepare_model", "count_trainable", "count_total", "trainable_state_dict",
           "adapter_modules"]
