# -*- coding: utf-8 -*-
"""PEFT benchmark 학습 루프 테스트.  실행: pytest tests/test_peft_benchmark.py -v

검증하는 불변조건
  1. train_classifier_tracked는 기존 train_classifier_simple과 같은 결과를 만든다
     (평가 호출 순서까지 같아 DataLoader shuffle의 RNG 소비가 일치 -> Day 8 baseline 재현 근거)
  2. step별 loss와 시간이 step 수만큼 기록된다
"""
import copy
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from conftest import *  # noqa

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))


class DummyTokenizer:
    def encode(self, text):
        return [4 + (ord(c) % 50) for c in text]


def _loaders():
    from finetune import NSMCDataset
    rows = [{"text": "가나다라" * (i % 3 + 1) + str(i), "label": i % 2} for i in range(40)]
    ds = NSMCDataset(rows, DummyTokenizer(), max_length=12)
    return (DataLoader(ds, batch_size=4, shuffle=True, drop_last=True),
            DataLoader(ds, batch_size=8, shuffle=False))


def test_tracked_loop_matches_train_classifier_simple():
    from model import GPTModel
    from adapters import prepare_model
    from finetune import train_classifier_simple
    from peft_benchmark import train_classifier_tracked

    torch.manual_seed(0)
    backbone = GPTModel(GPT_CONFIG_TINY)
    runs = []
    for use_tracked in (False, True):
        model = prepare_model(copy.deepcopy(backbone), "lora", head_seed=123)
        tr, va = _loaders()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
        if use_tracked:
            hist = train_classifier_tracked(model, tr, va, opt, "cpu", 2, eval_freq=3,
                                            eval_iter=2, warmup_steps=0)
            losses = [e["val_loss"] for e in hist["eval"]]
            assert len(hist["step_loss"]) == len(hist["step_time"]) == 2 * len(tr)
        else:
            _, losses, _, _, _ = train_classifier_simple(model, tr, va, opt, "cpu", 2,
                                                         eval_freq=3, eval_iter=2)
        runs.append((losses, [p.detach().clone() for p in model.parameters()]))

    assert runs[0][0] == runs[1][0]
    assert all(torch.equal(a, b) for a, b in zip(runs[0][1], runs[1][1]))
