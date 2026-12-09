# -*- coding: utf-8 -*-
"""
Full Fine-tuning · LoRA · DoRA 비교 실험.

REPORT 4.4의 Day 8 조건을 그대로 사용합니다.
  train 처음 4,000개 / val 처음 800개 (Smoke: 2,000 / 500, 2 epoch)
  batch 16 / 64, AdamW lr 5e-4, weight decay 0.1, 3 epoch, eval_freq 50, eval_iter 5

실행 하나마다 experiments/results/<scale>/<run_id>.json을 저장합니다.

seed에 대해:
  기존 Day 8 실행은 set_seed(42) 뒤 prepare_for_classification 안에서 torch.manual_seed(123)을
  다시 호출하므로, Head 초기화와 이후 DataLoader shuffle을 실제로 결정한 seed는 123입니다.
  여기서는 --seeds 값을 Head seed로 쓰므로 seed 123의 day8 실행이 기존 기록의 재현 실험이 됩니다.

예:
  python experiments/peft_benchmark.py --scale light --modes day8 --seeds 123 --device cpu   # 재현 확인
  python experiments/peft_benchmark.py --scale light --modes head_only day8 full lora dora --blocks all last
  python experiments/peft_benchmark.py --scale light --modes lora dora --ranks 2 4 8 16 64 --seeds 123
  python experiments/peft_benchmark.py --scale light --modes full --random-init
"""
import argparse
import io
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from adapters import (MODES, ADAPTERS, prepare_model, count_trainable, count_total,  # noqa: E402
                      trainable_state_dict)
from bpe import BPETokenizer  # noqa: E402
from configs import (SMOKE_CONFIG, LIGHT_CONFIG, BASIC_CONFIG,  # noqa: E402
                     SMOKE_DATA, LIGHT_DATA, BASIC_DATA, assert_vocab_match)
from finetune import (NSMCDataset, load_sentiment_jsonl, calc_loss_batch,  # noqa: E402
                      calc_accuracy_loader, evaluate_model)
from model import GPTModel  # noqa: E402
from train import load_checkpoint  # noqa: E402
from utils import set_seed, get_device  # noqa: E402
import attention_practice  # noqa: E402

# attention_practice.scaled_dot_product_attention에 디버그 print(masked), print(attn_weights)가 남아 있다.
# 매 forward마다 tensor를 출력하면 시간 측정이 왜곡되므로, 소스는 수정하지 않고 이 프로세스에서만 끈다.
attention_practice.print = lambda *args, **kwargs: None

SCALES = {
    "smoke": dict(config=SMOKE_CONFIG, data=SMOKE_DATA, ckpt="data/smoke_ckpt.pth",
                  n_train=2000, n_val=500, epochs=2),
    "light": dict(config=LIGHT_CONFIG, data=LIGHT_DATA, ckpt="data/light_ckpt.pth",
                  n_train=4000, n_val=800, epochs=3),
    "basic": dict(config=BASIC_CONFIG, data=BASIC_DATA, ckpt="data/basic_ckpt.pth",
                  n_train=4000, n_val=800, epochs=3),
}


# ---------------------------------------------------------------- 측정 도구
def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


class MemoryTracker:
    """학습 중 최대 메모리. CUDA는 allocator peak, MPS는 step마다 샘플링한 근사값, CPU는 측정하지 않음."""

    def __init__(self, device):
        self.device = device
        self.peak = 0
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        self.method = {"cuda": "torch.cuda.max_memory_allocated",
                       "mps": "torch.mps.current_allocated_memory (forward·backward 직후 샘플링 근사)"}.get(
                           device.type, "미측정 (CPU)")

    def sample(self):
        if self.device.type == "mps":
            self.peak = max(self.peak, torch.mps.current_allocated_memory())

    def result(self):
        if self.device.type == "cuda":
            return torch.cuda.max_memory_allocated(self.device)
        if self.device.type == "mps":
            return self.peak
        return None


def theoretical_memory(model):
    """fp32 기준 이론값: 전체 파라미터 + 학습 파라미터의 gradient + AdamW state 2개 (activation 제외)."""
    total, trainable = count_total(model), count_trainable(model)
    return {"params_bytes": total * 4, "grads_bytes": trainable * 4,
            "adam_state_bytes": trainable * 8, "total_bytes": total * 4 + trainable * 12}


def state_dict_bytes(state_dict):
    buf = io.BytesIO()
    torch.save(state_dict, buf)
    return buf.getbuffer().nbytes


# ---------------------------------------------------------------- 학습 루프
def train_classifier_tracked(model, train_loader, val_loader, optimizer, device, num_epochs,
                             eval_freq, eval_iter, pad_token_id=0, warmup_steps=5):
    """finetune.train_classifier_simple과 같은 순서로 동작하며 step 시간·loss·메모리를 기록합니다.

    평가 함수 호출 순서까지 같게 두어 RNG 소비(DataLoader shuffle)가 원본과 일치합니다.
    step 시간은 zero_grad ~ optimizer.step 구간만 synchronize로 측정합니다 (평가 시간 제외).
    """
    device = torch.device(device)
    history = {"step_loss": [], "eval": [], "epoch": [], "step_time": []}
    memory = MemoryTracker(device)
    examples_seen, global_step = 0, -1

    for epoch in range(num_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            synchronize(device)
            t0 = time.perf_counter()
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device, pad_token_id)
            memory.sample()   # forward 직후: activation이 남아 있는 시점
            loss.backward()
            memory.sample()   # backward 직후: gradient가 생긴 시점
            optimizer.step()
            synchronize(device)
            history["step_time"].append(time.perf_counter() - t0)
            history["step_loss"].append(loss.item())
            examples_seen += input_batch.shape[0]
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter, pad_token_id)
                history["eval"].append({"step": global_step, "train_loss": train_loss,
                                        "val_loss": val_loss})
                print(f"  Ep {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

        train_acc = calc_accuracy_loader(train_loader, model, device, eval_iter, pad_token_id)
        val_acc = calc_accuracy_loader(val_loader, model, device, eval_iter, pad_token_id)
        history["epoch"].append({"epoch": epoch + 1, "train_acc_sampled": train_acc,
                                 "val_acc_sampled": val_acc})
        print(f"  Epoch {epoch+1}: train acc(sampled) {train_acc*100:.2f}% | "
              f"val acc(sampled) {val_acc*100:.2f}%")

    times = history["step_time"][warmup_steps:] or history["step_time"]
    history["examples_seen"] = examples_seen
    history["peak_memory_bytes"] = memory.result()
    history["memory_method"] = memory.method
    history["mean_step_time_s"] = sum(times) / len(times)
    history["train_time_s"] = sum(history["step_time"])
    return history


# ---------------------------------------------------------------- 실험 실행
class ScaleData:
    """규모별 tokenizer와 encode된 Dataset. 실행마다 다시 encode하지 않도록 한 번만 만듭니다."""

    def __init__(self, scale, n_train, n_val, n_test):
        spec = SCALES[scale]
        self.config = spec["config"]
        self.ckpt = ROOT / spec["ckpt"]
        self.tok = BPETokenizer(vocab_size=spec["data"]["vocab_size"]).load(
            ROOT / spec["data"]["vocab_path"])
        assert_vocab_match(self.config, self.tok)
        self.pad = self.tok.get_pad_id()
        max_len = self.config["context_length"]
        t0 = time.time()

        def ds(name, n):
            rows = load_sentiment_jsonl(ROOT / f"data/nsmc_sentiment_{name}.jsonl", limit=n)
            return NSMCDataset(rows, self.tok, max_length=max_len, pad_token_id=self.pad)

        self.train_ds, self.val_ds = ds("train", n_train), ds("val", n_val)
        self.test_ds = ds("test", n_test) if n_test else None
        print(f"[{scale}] encode {time.time()-t0:.1f}s | train {len(self.train_ds)} / "
              f"val {len(self.val_ds)} / test {len(self.test_ds) if self.test_ds else 0}")

    def loaders(self, batch_size):
        # finetune 노트북의 sentiment_loaders와 같은 설정
        tr = DataLoader(self.train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
        va = DataLoader(self.val_ds, batch_size=64, shuffle=False)
        te = DataLoader(self.test_ds, batch_size=64, shuffle=False) if self.test_ds else None
        return tr, va, te


def run_id(scale, mode, blocks, rank, seed, lr, random_init, detach_norm):
    parts = [scale, mode]
    if mode in ADAPTERS:
        parts += [blocks, f"r{rank}"]
    if detach_norm and mode == "dora":
        parts.append("detach")
    if random_init:
        parts.append("randinit")
    parts += [f"lr{lr:g}", f"s{seed}"]
    return "_".join(parts)


def run_one(data, scale, mode, blocks, rank, alpha, seed, lr, epochs, device, args):
    set_seed(seed)
    backbone = GPTModel(data.config)
    if not args.random_init:
        load_checkpoint(backbone, None, data.ckpt, "cpu")
    backbone.to(device)
    extra = {"detach_norm": args.detach_norm} if mode == "dora" else {}
    model = prepare_model(backbone, mode, num_classes=2, blocks=blocks, rank=rank, alpha=alpha,
                          head_seed=seed, **extra).to(device)

    train_loader, val_loader, test_loader = data.loaders(args.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)

    trainable, total = count_trainable(model), count_total(model)
    # Adapter가 추가한 파라미터를 뺀 분류 모델 크기 = Full Fine-tuning의 학습 파라미터 수
    adapter_params = sum(p.numel() for n, p in model.named_parameters()
                         if n.endswith((".A", ".B", ".m")))
    base_total = total - adapter_params
    print(f"  학습 parameter {trainable:,} / 분류 모델 {base_total:,} "
          f"({trainable/base_total*100:.3f}%)")
    wall0 = time.perf_counter()
    hist = train_classifier_tracked(model, train_loader, val_loader, optimizer, device, epochs,
                                    args.eval_freq, args.eval_iter, data.pad)
    wall = time.perf_counter() - wall0

    # 최종 평가: REPORT 4.4와 같이 전체 subset (num_batches=None)
    model.eval()
    acc = lambda dl: calc_accuracy_loader(dl, model, device, None, data.pad) if dl else None
    result = {
        "scale": scale, "mode": mode, "blocks": blocks if mode in ADAPTERS else None,
        "rank": rank if mode in ADAPTERS else None,
        "alpha": alpha if mode in ADAPTERS else None,
        "detach_norm": args.detach_norm if mode == "dora" else None,
        "random_init": args.random_init, "seed": seed, "lr": lr,
        "weight_decay": args.weight_decay, "epochs": epochs, "batch_size": args.batch_size,
        "n_train": len(data.train_ds), "n_val": len(data.val_ds),
        "n_test": len(data.test_ds) if data.test_ds else 0,
        "trainable_params": trainable, "total_params": total,
        "adapter_params": adapter_params, "base_total_params": base_total,
        "trainable_ratio": trainable / base_total,
        "train_acc": acc(DataLoader(data.train_ds, batch_size=64, shuffle=False)),
        "val_acc": acc(val_loader), "test_acc": acc(test_loader),
        "mean_step_time_s": hist["mean_step_time_s"], "train_time_s": hist["train_time_s"],
        "wall_time_with_eval_s": wall,
        "peak_memory_bytes": hist["peak_memory_bytes"], "memory_method": hist["memory_method"],
        "theoretical_memory": theoretical_memory(model),
        "trainable_ckpt_bytes": state_dict_bytes(trainable_state_dict(model)),
        "full_ckpt_bytes": state_dict_bytes(model.state_dict()),
        "eval_history": hist["eval"], "epoch_history": hist["epoch"],
        "step_loss": hist["step_loss"],
        "env": {"device": str(device), "torch": torch.__version__,
                "platform": platform.platform(),
                "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    print(f"  => val {result['val_acc']*100:.2f}% | test "
          f"{(result['test_acc'] or 0)*100:.2f}% | step {result['mean_step_time_s']*1000:.2f}ms")
    return result


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--scale", choices=SCALES, default="light")
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--blocks", nargs="+", choices=["all", "last"], default=["all"],
                   help="lora/dora 적용 범위 (다른 mode는 무시)")
    p.add_argument("--ranks", nargs="+", type=int, default=[4])
    p.add_argument("--alpha-ratio", type=float, default=2.0,
                   help="alpha = ratio * rank. rank를 바꿔도 scaling(alpha/rank)이 일정하도록")
    p.add_argument("--seeds", nargs="+", type=int, default=[123, 124, 125])
    p.add_argument("--lrs", nargs="+", type=float, default=[5e-4])
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=None, help="기본값: 규모별 REPORT 4.4 조건")
    p.add_argument("--n-train", type=int, default=None)
    p.add_argument("--n-val", type=int, default=None)
    p.add_argument("--n-test", type=int, default=800, help="0이면 test 평가 생략")
    p.add_argument("--eval-freq", type=int, default=50)
    p.add_argument("--eval-iter", type=int, default=5)
    p.add_argument("--random-init", action="store_true", help="사전 학습 checkpoint를 불러오지 않음")
    p.add_argument("--detach-norm", action="store_true", help="DoRA의 norm을 상수로 취급")
    p.add_argument("--device", default=None, help="cpu / mps / cuda (기본: 자동)")
    p.add_argument("--out-dir", default=str(ROOT / "experiments" / "results"))
    p.add_argument("--skip-existing", action="store_true", help="같은 run_id 결과가 있으면 건너뜀")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    spec = SCALES[args.scale]
    epochs = args.epochs or spec["epochs"]
    device = torch.device(args.device) if args.device else get_device()
    out_dir = Path(args.out_dir) / args.scale
    out_dir.mkdir(parents=True, exist_ok=True)

    data = ScaleData(args.scale, args.n_train or spec["n_train"], args.n_val or spec["n_val"],
                     args.n_test)
    print(f"device {device} | epochs {epochs} | 결과 {out_dir}")

    for mode in args.modes:
        blocks_list = args.blocks if mode in ADAPTERS else ["all"]
        ranks = args.ranks if mode in ADAPTERS else [None]
        for blocks in blocks_list:
            for rank in ranks:
                for lr in args.lrs:
                    for seed in args.seeds:
                        rid = run_id(args.scale, mode, blocks, rank, seed, lr,
                                     args.random_init, args.detach_norm)
                        path = out_dir / f"{rid}.json"
                        if args.skip_existing and path.exists():
                            print(f"[skip] {rid}")
                            continue
                        print(f"[run] {rid}")
                        alpha = args.alpha_ratio * rank if rank else None
                        result = run_one(data, args.scale, mode, blocks, rank or 0, alpha or 0,
                                         seed, lr, epochs, device, args)
                        result["run_id"] = rid
                        path.write_text(json.dumps(result, ensure_ascii=False, indent=1),
                                        encoding="utf-8")


if __name__ == "__main__":
    main()
