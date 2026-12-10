# -*- coding: utf-8 -*-
"""
학습 방식별 학습 step 메모리를 PyTorch 메모리 프로파일러로 측정합니다 (CPU에서도 동작).

학습 결과와 무관하게 메모리 구성만 보면 되므로 짧게 몇 step만 실행합니다.
peak 시점의 메모리를 범주별로 나눠 기록합니다.

  PARAMETER        모델 가중치 (동결 포함)
  OPTIMIZER_STATE  AdamW의 exp_avg, exp_avg_sq (학습 파라미터 x 2)
  GRADIENT         학습 파라미터의 gradient
  ACTIVATION       역전파를 위해 저장한 중간 결과
  TEMPORARY 등     연산 중 잠깐 쓰는 메모리

  python experiments/memory_profile.py --scale light basic

주의: torch.profiler._memory_profiler는 PyTorch 내부(비공개) API입니다. 버전이 바뀌면 동작이 달라질 수 있습니다.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import attention_practice  # noqa: E402
from adapters import ADAPTERS, count_trainable, prepare_model  # noqa: E402
from finetune import calc_loss_batch  # noqa: E402
from model import GPTModel  # noqa: E402
from peft_benchmark import SCALES  # noqa: E402

attention_practice.print = lambda *args, **kwargs: None   # 디버그 print 비활성화 (peft_benchmark와 동일)

CATEGORIES = ["PARAMETER", "OPTIMIZER_STATE", "INPUT", "TEMPORARY", "ACTIVATION", "GRADIENT",
              "AUTOGRAD_DETAIL", "UNKNOWN"]
SETTINGS = [("head_only", "all"), ("day8", "all"), ("full", "all"), ("lora", "all"),
            ("lora", "last"), ("dora", "all"), ("dora", "last")]


def profile_steps(model, optimizer, x, y, steps):
    from torch.profiler._memory_profiler import MemoryProfileTimeline, _CATEGORY_TO_INDEX
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True, record_shapes=True,
                 with_stack=True) as prof:
        for _ in range(steps):
            optimizer.zero_grad()
            calc_loss_batch(x, y, model, "cpu").backward()
            optimizer.step()
    timeline = MemoryProfileTimeline(prof._memory_profile())
    _, sizes = timeline._coalesce_timeline("cpu")
    # 각 시점의 범주별 크기. 0번 칸은 비어 있고 1번부터 _CATEGORY_TO_INDEX 순서
    order = sorted(_CATEGORY_TO_INDEX.items(), key=lambda kv: kv[1])
    names = [c.name if c is not None else "UNKNOWN" for c, _ in order]
    totals = [sum(s) for s in sizes]
    peak_i = max(range(len(totals)), key=totals.__getitem__)
    breakdown = {name: sizes[peak_i][i + 1] for i, name in enumerate(names)}
    return totals[peak_i], breakdown


def run(scale, mode, blocks, rank, alpha, batch_size, steps, seed):
    cfg = SCALES[scale]["config"]
    torch.manual_seed(seed)
    model = prepare_model(GPTModel(cfg), mode, blocks=blocks, rank=rank, alpha=alpha)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.1)
    x = torch.randint(1, cfg["vocab_size"], (batch_size, cfg["context_length"]))
    y = torch.randint(0, 2, (batch_size,))
    peak, breakdown = profile_steps(model, optimizer, x, y, steps)
    return {"scale": scale, "mode": mode, "blocks": blocks if mode in ADAPTERS else None,
            "rank": rank if mode in ADAPTERS else None, "batch_size": batch_size,
            "context_length": cfg["context_length"], "steps": steps,
            "trainable_params": count_trainable(model), "peak_bytes": peak,
            "breakdown_bytes": breakdown, "device": "cpu", "torch": torch.__version__,
            "method": "torch.profiler memory timeline (profile_memory=True), peak 시점 범주별 합"}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--scale", nargs="+", default=["light", "basic"])
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--alpha-ratio", type=float, default=2.0)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--steps", type=int, default=3, help="AdamW state는 첫 step에 생기므로 2 이상")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--out", default=str(ROOT / "experiments" / "results" / "memory"))
    args = p.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    for scale in args.scale:
        rows = []
        for mode, blocks in SETTINGS:
            r = run(scale, mode, blocks, args.rank, args.alpha_ratio * args.rank,
                    args.batch_size, args.steps, args.seed)
            rows.append(r)
            b = {k: v / 2**20 for k, v in r["breakdown_bytes"].items()}
            name = mode + (f"-{blocks}" if mode in ADAPTERS else "")
            print(f"[{scale}] {name:10s} peak {r['peak_bytes']/2**20:7.2f} MB | "
                  f"param {b['PARAMETER']:.2f} opt {b['OPTIMIZER_STATE']:.2f} "
                  f"grad {b['GRADIENT']:.2f} act {b['ACTIVATION']:.2f} "
                  f"tmp {b['TEMPORARY']:.2f} other {b['AUTOGRAD_DETAIL'] + b['UNKNOWN']:.2f}")
        (out / f"memory_{scale}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                                                  encoding="utf-8")


if __name__ == "__main__":
    main()
