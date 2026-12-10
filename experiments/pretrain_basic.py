"""
Basic 규모 사전 학습. 노트북 RUN_BASIC 셀과 같은 설정을 스크립트로 돌립니다(백그라운드 실행용).
결과: data/nsmc_bpe_vocab_basic.json, data/basic_ckpt.pth, data/loss_basic.png

    python -u experiments/pretrain_basic.py
"""
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)  # configs의 vocab_path가 상대 경로(data/...)라서
sys.path.insert(0, str(ROOT / "src"))
from bpe import BPETokenizer  # noqa: E402
from configs import BASIC_CONFIG, BASIC_DATA, BASIC_TRAIN, assert_vocab_match  # noqa: E402
from dataset import create_dataloader_v1  # noqa: E402
from model import GPTModel  # noqa: E402
from train import plot_losses, train_model_simple  # noqa: E402
from utils import count_parameters, get_device, set_seed  # noqa: E402

corpus = Path("data/nsmc_lm_train.txt").read_text(encoding="utf-8")
val_corpus = Path("data/nsmc_lm_val.txt").read_text(encoding="utf-8")
device = get_device()

tok = BPETokenizer(vocab_size=BASIC_DATA["vocab_size"])
if Path(BASIC_DATA["vocab_path"]).exists():
    tok.load(BASIC_DATA["vocab_path"])
else:
    t0 = time.time()
    tok.train(corpus[:BASIC_DATA["chars"]]).save(BASIC_DATA["vocab_path"])
    print(f"BPE 학습 {time.time()-t0:.0f}초", flush=True)
assert_vocab_match(BASIC_CONFIG, tok)

ctx = BASIC_CONFIG["context_length"]
t0 = time.time()
tr = create_dataloader_v1(corpus[:BASIC_DATA["chars"]], tok, batch_size=BASIC_TRAIN["batch_size"],
                          max_length=ctx, stride=ctx, drop_last=True, shuffle=True)
va = create_dataloader_v1(val_corpus, tok, batch_size=BASIC_TRAIN["batch_size"],
                          max_length=ctx, stride=ctx, drop_last=False, shuffle=False)
print(f"encode {time.time()-t0:.0f}초 | train {len(tr.dataset):,}개 / val {len(va.dataset):,}개 sample",
      flush=True)

set_seed(42)
model = GPTModel(BASIC_CONFIG).to(device)
print(f"파라미터 {count_parameters(model):,} | {len(tr)} steps/epoch | device {device}", flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=BASIC_TRAIN["learning_rate"],
                        weight_decay=BASIC_TRAIN["weight_decay"])
t0 = time.time()
tl, vl, seen = train_model_simple(model, tr, va, opt, device, num_epochs=BASIC_TRAIN["num_epochs"],
                                  eval_freq=BASIC_TRAIN["eval_freq"], eval_iter=BASIC_TRAIN["eval_iter"],
                                  start_context="이 영화는", tokenizer=tok,
                                  grad_clip=BASIC_TRAIN["grad_clip"], ckpt_path="data/basic_ckpt.pth")
print(f"총 {time.time()-t0:.0f}초 | tokens seen {seen[-1]:,} | "
      f"train/val {tl[0]:.3f}/{vl[0]:.3f} -> {tl[-1]:.3f}/{vl[-1]:.3f}", flush=True)
plot_losses(torch.linspace(0, BASIC_TRAIN["num_epochs"], len(tl)), seen, tl, vl,
            path="data/loss_basic.png")
