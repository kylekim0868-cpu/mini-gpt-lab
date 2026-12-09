# -*- coding: utf-8 -*-
"""
peft_benchmark.py 결과(json)를 모아 표와 그래프를 만듭니다.

  python experiments/plot_results.py --scale light
  python experiments/plot_results.py --scale light basic --out experiments/results/figures

출력
  summary_<scale>.md          설정별 seed 평균 ± 표준편차 표 (REPORT 8장에 옮겨 적는 용도)
  accuracy_vs_params_<scale>.png
  cost_<scale>.png            step 시간 · peak memory
  loss_curve_<scale>.png      평가 시점별 validation loss
  rank_sweep_<scale>.png      rank별 val accuracy (rank 결과가 2개 이상일 때)
"""
import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ORDER = ["head_only", "day8", "full", "lora", "dora"]
COLORS = {"head_only": "#9aa0a6", "day8": "#5f6368", "full": "#1a73e8",
          "lora": "#e8710a", "dora": "#188038"}


def load_results(result_dir, scale):
    return [json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((Path(result_dir) / scale).glob("*.json"))]


def label(r):
    name = r["mode"]
    if r["mode"] in ("lora", "dora"):
        name += f"-{r['blocks']}-r{r['rank']}"
        if r.get("detach_norm"):
            name += "-detach"
    if r.get("random_init"):
        name += " (random init)"
    if r["lr"] != 5e-4:
        name += f" lr={r['lr']:g}"
    return name


def group(results):
    groups = defaultdict(list)
    for r in results:
        groups[label(r)].append(r)
    key = lambda item: (ORDER.index(item[1][0]["mode"]), item[1][0].get("blocks") or "",
                        item[1][0].get("rank") or 0, item[0])
    return dict(sorted(groups.items(), key=key))


def mean_std(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def fmt(m, s, scale=1.0, digits=2, unit=""):
    if m is None:
        return "미측정"
    return f"{m*scale:.{digits}f}{unit}" + (f" ± {s*scale:.{digits}f}" if s else "")


def summary_table(groups):
    head = ("| 설정 | seed 수 | 학습 parameter | 비율 | Val Acc (%) | Test Acc (%) | "
            "Step 시간 (ms) | Peak Memory (MB) | 학습 ckpt (KB) |")
    lines = [head, "|" + " --- |" * 9]
    for name, rs in groups.items():
        r0 = rs[0]
        cells = [name, str(len(rs)), f"{r0['trainable_params']:,}",
                 f"{r0['trainable_ratio']*100:.2f}%",
                 fmt(*mean_std([r["val_acc"] for r in rs]), 100),
                 fmt(*mean_std([r["test_acc"] for r in rs]), 100),
                 fmt(*mean_std([r["mean_step_time_s"] for r in rs]), 1000),
                 fmt(*mean_std([r["peak_memory_bytes"] for r in rs]), 1 / 2**20, 1),
                 f"{r0['trainable_ckpt_bytes']/1024:.1f}"]
        lines.append("| " + " | ".join(cells) + " |")
    env = groups[next(iter(groups))][0]["env"]
    lines.append("")
    lines.append(f"실행 환경: {env['device']} {env.get('gpu') or ''} / torch {env['torch']}")
    return "\n".join(lines)


def plot_accuracy_vs_params(groups, path, scale):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, rs in groups.items():
        m, s = mean_std([r["val_acc"] for r in rs])
        x = rs[0]["trainable_ratio"] * 100
        mode = rs[0]["mode"]
        ax.errorbar(x, m * 100, yerr=(s or 0) * 100, fmt="o", capsize=3,
                    color=COLORS[mode], mfc="white" if rs[0].get("random_init") else COLORS[mode])
        # LoRA·DoRA는 같은 위치 근처에 찍히므로 LoRA 라벨은 왼쪽, 나머지는 오른쪽에 표시
        left = mode == "lora"
        dy = -12 if mode == "head_only" else 4   # head_only는 LoRA 라벨과 겹치지 않도록 아래에
        ax.annotate(name, (x, m * 100), textcoords="offset points",
                    xytext=(-7 if left else 7, dy), ha="right" if left else "left", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Trainable parameters (% of classification model, log)")
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_title(f"[{scale}] Accuracy vs trainable parameters")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_cost(groups, path, scale):
    names = list(groups)
    colors = [COLORS[groups[n][0]["mode"]] for n in names]
    step = [mean_std([r["mean_step_time_s"] for r in groups[n]]) for n in names]
    mem = [mean_std([r["peak_memory_bytes"] for r in groups[n]]) for n in names]
    has_mem = any(m for m, _ in mem)
    # CPU 실행에는 allocator peak가 없다. 메모리는 memory_profile.py 결과(memory_breakdown.png)로 따로 그린다.
    fig, axes = plt.subplots(1, 2 if has_mem else 1, figsize=(11 if has_mem else 6.5, 4.5),
                             squeeze=False)
    axes = axes[0]
    axes[0].bar(names, [(m or 0) * 1000 for m, _ in step],
                yerr=[(s or 0) * 1000 for _, s in step], color=colors, capsize=3)
    axes[0].set_ylabel("Mean step time (ms)")
    if has_mem:
        axes[1].bar(names, [(m or 0) / 2**20 for m, _ in mem], color=colors)
        axes[1].set_ylabel("Peak memory (MB)")
    for ax in axes:
        ax.tick_params(axis="x", rotation=45, labelsize=8)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(f"[{scale}] Training step time (CPU, mean of 3 seeds)" if not has_mem else f"[{scale}] Training cost")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_loss_curves(groups, path, scale):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, rs in groups.items():
        r = rs[0]   # 첫 seed의 곡선
        steps = [e["step"] for e in r["eval_history"]]
        ax.plot(steps, [e["val_loss"] for e in r["eval_history"]], label=name,
                color=COLORS[r["mode"]],
                linestyle="--" if r.get("blocks") == "last" or r.get("random_init") else "-")
    ax.set_xlabel("Step"); ax.set_ylabel("Validation loss (sampled)")
    ax.set_title(f"[{scale}] Validation loss (first seed)")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_rank_sweep(results, path, scale):
    by = defaultdict(lambda: defaultdict(list))
    for r in results:
        if r["mode"] in ("lora", "dora") and not r.get("random_init") and r["lr"] == 5e-4 \
                and not r.get("detach_norm"):
            by[f"{r['mode']}-{r['blocks']}"][r["rank"]].append(r["val_acc"])
    by = {k: v for k, v in by.items() if len(v) >= 2}
    if not by:
        return False
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, ranks in by.items():
        xs = sorted(ranks)
        ms = [statistics.mean(ranks[x]) * 100 for x in xs]
        ax.plot(xs, ms, marker="o", label=name, color=COLORS[name.split("-")[0]],
                linestyle="--" if name.endswith("last") else "-")
    for ref in ("full", "day8"):
        accs = [r["val_acc"] for r in results if r["mode"] == ref and not r.get("random_init")
                and r["lr"] == 5e-4]
        if accs:
            ax.axhline(statistics.mean(accs) * 100, color=COLORS[ref], linestyle=":", label=ref)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Rank"); ax.set_ylabel("Validation accuracy (%)")
    ax.set_title(f"[{scale}] Rank sweep"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return True


def plot_memory(memory_dir, out, scales):
    """memory_profile.py 결과로 peak 메모리 구성을 누적 막대로 그립니다.

    DoRA는 프로파일러가 activation을 분류하지 못해 기타(AUTOGRAD_DETAIL·UNKNOWN)로 잡히므로
    activation과 기타를 합쳐 한 범주로 표시합니다.
    """
    data = {s: json.loads(p.read_text(encoding="utf-8")) for s in scales
            if (p := Path(memory_dir) / f"memory_{s}.json").exists()}
    if not data:
        return False
    parts = [("Parameters", ["PARAMETER"], "#9aa0a6"),
             ("Optimizer state", ["OPTIMIZER_STATE"], "#1a73e8"),
             ("Gradients", ["GRADIENT"], "#e8710a"),
             ("Activations & other", ["ACTIVATION", "AUTOGRAD_DETAIL", "UNKNOWN", "TEMPORARY",
                                      "INPUT"], "#188038")]
    fig, axes = plt.subplots(1, len(data), figsize=(5.5 * len(data), 4.5), squeeze=False)
    for ax, (scale, rows) in zip(axes[0], data.items()):
        names = [r["mode"] + (f"-{r['blocks']}" if r["blocks"] else "") for r in rows]
        bottom = [0.0] * len(rows)
        for label_, keys, color in parts:
            vals = [sum(r["breakdown_bytes"].get(k, 0) for k in keys) / 2**20 for r in rows]
            ax.bar(names, vals, bottom=bottom, label=label_, color=color)
            bottom = [b + v for b, v in zip(bottom, vals)]
        ax.set_title(f"[{scale}] Peak training memory (CPU profiler, batch {rows[0]['batch_size']})")
        ax.set_ylabel("MB")
        ax.tick_params(axis="x", rotation=45, labelsize=8)
        ax.grid(axis="y", alpha=0.3)
    axes[0][0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(Path(out) / "memory_breakdown.png", dpi=150); plt.close(fig)
    return True


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--scale", nargs="+", default=["light"])
    p.add_argument("--results", default=str(ROOT / "experiments" / "results"))
    p.add_argument("--out", default=str(ROOT / "experiments" / "results" / "figures"))
    p.add_argument("--main-rank", type=int, default=4, help="본 비교 그래프에 사용할 LoRA·DoRA rank")
    args = p.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    for scale in args.scale:
        results = load_results(args.results, scale)
        if not results:
            print(f"[{scale}] 결과 없음: {Path(args.results) / scale}")
            continue
        groups = group(results)
        table = summary_table(groups)
        (out / f"summary_{scale}.md").write_text(table + "\n", encoding="utf-8")
        print(f"\n[{scale}] {len(results)}개 실행\n{table}")
        # 본 비교 그래프는 기본 설정(rank 기본값, lr 5e-4, 사전 학습 checkpoint)만 그린다.
        # rank sweep 등 추가 실험은 표(summary)와 rank_sweep 그래프에만 포함한다.
        main_groups = {n: rs for n, rs in groups.items()
                       if rs[0].get("rank") in (None, args.main_rank) and rs[0]["lr"] == 5e-4
                       and not rs[0].get("random_init") and not rs[0].get("detach_norm")}
        plot_accuracy_vs_params(main_groups, out / f"accuracy_vs_params_{scale}.png", scale)
        plot_cost(main_groups, out / f"cost_{scale}.png", scale)
        plot_loss_curves(main_groups, out / f"loss_curve_{scale}.png", scale)
        plot_rank_sweep(results, out / f"rank_sweep_{scale}.png", scale)
        print(f"그래프 저장: {out}")
    plot_memory(Path(args.results) / "memory", out, ["light", "basic"])


if __name__ == "__main__":
    main()
