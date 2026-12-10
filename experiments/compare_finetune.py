"""
FFT / LoRA / DoRA 감성 분류 미세 튜닝 비교.  (과제 범위 밖 추가 실험)

같은 backbone(--scale light: data/light_ckpt.pth, basic: data/basic_ckpt.pth), 같은 NSMC 데이터, 같은 seed에서 방식만 바꿔 비교합니다.
  fft      모든 parameter 학습 (out_head만 2 class로 교체)
  fft_split  fft인데 임베딩·새 head는 lr, 몸통(블록·final_norm)은 lr * --body-ratio
  fft_noemb  fft에서 token·position 임베딩만 고정 (임베딩 학습의 효과를 가르는 대조군)
  partial  Day 8 방식: 마지막 TransformerBlock + final_norm + 새 head만 학습
  lora     attention·FFN의 Linear에 LoRA adapter, 새 head는 전부 학습
  lora_emb lora + token·position 임베딩도 전부 학습 (fft_noemb의 반대편 대조군)
  dora     lora와 같은 설정 + use_dora=True
  dora_emb dora + token·position 임베딩도 전부 학습

실행 (저장소 루트에서, peft 필요: pip install peft):
    python experiments/compare_finetune.py --seeds 0 1 2 --lrs 3e-4 1e-3 3e-3 --out data/compare.json
"""
import argparse
import contextlib
import io
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from bpe import BPETokenizer  # noqa: E402
from configs import BASIC_CONFIG, BASIC_DATA, LIGHT_CONFIG, LIGHT_DATA  # noqa: E402
from finetune import (NSMCDataset, calc_accuracy_loader, calc_loss_loader,  # noqa: E402
                      load_sentiment_jsonl, prepare_for_classification,
                      train_classifier_simple)
from model import GPTModel  # noqa: E402
from train import load_checkpoint  # noqa: E402
from utils import get_device, set_seed  # noqa: E402

# attention의 W_query/W_key/W_value/out_proj와 FFN의 두 Linear. 문자열이면 정규식 전체 일치.
LORA_TARGETS = r".*\.(W_query|W_key|W_value|out_proj|ff\.layers\.(0|2))"
METHODS = ["fft", "fft_split", "fft_noemb", "partial", "lora", "lora_emb", "dora", "dora_emb"]
SCALES = {"light": (LIGHT_CONFIG, LIGHT_DATA, "data/light_ckpt.pth"),
          "basic": (BASIC_CONFIG, BASIC_DATA, "data/basic_ckpt.pth")}


def build(method, seed, device, rank, alpha, cfg, ckpt):
    """같은 backbone 가중치와 같은 새 head 초기값에서 method별 모델을 만듭니다."""
    model = GPTModel(cfg).to(device)
    load_checkpoint(model, None, ROOT / ckpt, device)
    set_seed(seed)  # head 초기값(과 LoRA A)이 method와 상관없이 seed로만 정해지게
    if method == "partial":
        return prepare_for_classification(model).to(device)

    model.out_head = nn.Linear(model.out_head.in_features, 2).to(device)
    if method in ("fft", "fft_split", "fft_noemb"):
        if method == "fft_noemb":  # 임베딩만 고정하고 나머지는 fft와 같음
            model.tok_emb.requires_grad_(False)
            model.pos_emb.requires_grad_(False)
        return model

    for p in model.parameters():
        p.requires_grad = False
    model.out_head.requires_grad_(True)
    ids = torch.randint(0, cfg["vocab_size"], (2, 16), device=device)
    model.eval()
    with torch.no_grad():
        ref = model(ids)
    cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, target_modules=LORA_TARGETS,
                     modules_to_save=["out_head"] + (["tok_emb", "pos_emb"] if method.endswith("_emb") else []),
                     use_dora=method.startswith("dora"))
    peft_model = get_peft_model(model, cfg).to(device)
    peft_model.eval()
    with torch.no_grad():  # B=0(DoRA는 magnitude=||W||)이라 시작 출력은 원래 모델과 같아야 함
        assert torch.allclose(peft_model(ids), ref, atol=1e-5), "adapter가 시작부터 출력을 바꿈"
    return peft_model


def run_one(method, seed, lr, args, device, loaders):
    tr_dl, va_dl, te_dl, pad = loaders
    cfg, _, ckpt = SCALES[args.scale]
    model = build(method, seed, device, args.rank, args.alpha, cfg, ckpt)
    params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    groups = params
    if method == "fft_split":  # 임베딩·새 head는 lr, 몸통은 lr * body_ratio
        body = [p for n, p in model.named_parameters() if n.startswith(("trf_blocks", "final_norm"))]
        body_ids = {id(p) for p in body}
        groups = [{"params": [p for p in params if id(p) not in body_ids], "lr": lr},
                  {"params": body, "lr": lr * args.body_ratio}]
    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=0.1)
    set_seed(seed)  # 데이터 순서·dropout이 method와 상관없이 같은 출발점에서 시작
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        train_classifier_simple(model, tr_dl, va_dl, opt, device, num_epochs=args.epochs,
                                eval_freq=10**9, eval_iter=1, pad_token_id=pad)
    secs = time.time() - t0
    res = {"method": method, "seed": seed, "lr": lr, "trainable": n_train, "secs": round(secs, 1)}
    for name, dl, nb in [("train", tr_dl, 50), ("val", va_dl, None), ("test", te_dl, None)]:  # train은 800개
        res[f"{name}_acc"] = calc_accuracy_loader(dl, model, device, nb, pad)
    with torch.no_grad():
        model.eval()
        res["val_loss"] = calc_loss_loader(va_dl, model, device, None, pad)
    return res


def summarize(rows):
    """(method, lr)별 seed 평균±표준편차. val 평균이 가장 높은 lr을 method마다 * 로 표시."""
    groups = {}
    for r in rows:
        groups.setdefault((r["method"], r["lr"]), []).append(r)
    best = {}
    for (m, lr), g in groups.items():
        v = statistics.mean(x["val_acc"] for x in g)
        if m not in best or v > best[m][0]:
            best[m] = (v, lr)

    def ms(g, k):
        xs = [x[k] * 100 for x in g]
        return f"{statistics.mean(xs):5.2f}±{statistics.pstdev(xs):4.2f}"

    print(f"\n{'method':8s} {'lr':>7s} {'trainable':>10s} {'train':>11s} {'val':>11s} "
          f"{'test':>11s} {'val_loss':>8s} {'sec':>5s}  seeds")
    for m in METHODS:
        for (mm, lr), g in sorted(groups.items(), key=lambda kv: kv[0][1]):
            if mm != m:
                continue
            star = "*" if best[m][1] == lr else " "
            print(f"{m:8s} {lr:7.0e} {g[0]['trainable']:10,d} {ms(g, 'train_acc')} "
                  f"{ms(g, 'val_acc')} {ms(g, 'test_acc')} "
                  f"{statistics.mean(x['val_loss'] for x in g):8.3f} "
                  f"{statistics.mean(x['secs'] for x in g):5.1f} {star} n={len(g)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=list(SCALES), default="light")
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--lrs", nargs="+", type=float, default=[3e-4, 1e-3, 3e-3])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--n-train", type=int, default=4000)
    ap.add_argument("--n-test", type=int, default=2000)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--body-ratio", type=float, default=0.1, help="fft_split의 몸통 lr 비율")
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--out", default=None, help="실행마다 쌓는 결과 JSON 경로")
    args = ap.parse_args()

    device = get_device()
    cfg, data_cfg, _ = SCALES[args.scale]
    tok = BPETokenizer(vocab_size=data_cfg["vocab_size"]).load(ROOT / data_cfg["vocab_path"])
    pad, ctx = tok.get_pad_id(), cfg["context_length"]

    def dl(name, limit, **kw):
        rows = load_sentiment_jsonl(ROOT / f"data/nsmc_sentiment_{name}.jsonl", limit=limit)
        return DataLoader(NSMCDataset(rows, tok, max_length=ctx, pad_token_id=pad), **kw)

    loaders = (dl("train", args.n_train, batch_size=16, shuffle=True, drop_last=True),
               dl("val", None, batch_size=64),
               dl("test", args.n_test, batch_size=64), pad)
    print(f"scale {args.scale} | device {device} | train {args.n_train} / val 전체 / test {args.n_test} | "
          f"epochs {args.epochs} | LoRA r={args.rank} alpha={args.alpha} | body_ratio {args.body_ratio}")

    rows = []
    for lr in args.lrs:
        for m in args.methods:
            for s in args.seeds:
                r = run_one(m, s, lr, args, device, loaders)
                rows.append(r)
                print(f"{m:8s} lr={lr:.0e} seed={s} trainable={r['trainable']:,} "
                      f"val {r['val_acc']*100:.2f}% test {r['test_acc']*100:.2f}% ({r['secs']}s)",
                      flush=True)
                if args.out:
                    Path(args.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    summarize(rows)


if __name__ == "__main__":
    main()
