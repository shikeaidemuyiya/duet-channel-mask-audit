"""探针：100 轮训练把 CCM 的掩码改变了多少？

`probe_ccm_structure` 只看了"p 依赖什么"（结构），这里问"训练改了 p 多少"（可塑性）。
两者合起来才能说清 DUET 的通道耦合模块到底在做什么：

- 若 p 与初始化时的 p 高度相关（或密度只动 1%），则"学习耦合"这件事没有发生，
  掩码是一个**由 A 的初始化决定的固定随机算子**；
- 若相关很低但密度不变，则学到了结构但没学到密度（此时 rsp 的等价就更奇怪）；
- 若两者都变，则 DUET 确实在学掩码，N4c 的等价需要另找解释。

做法：同一 seed、同一批测试窗，先算初始化时的 p，再用官方超参训 100 轮，再算 p。
比较 (a) 密度、(b) 逐元素 Pearson 相关（跨样本×跨对摊平）、(c) 均值矩阵的 Spearman。

    python -m experiments.probe_mask_drift --datasets ETTh1 ETTm1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.tfb_loader import LoadSpec, load  # noqa: E402
from experiments.probe_ccm_structure import OFFICIAL, build, prob  # noqa: E402
from experiments.run_l0_diagnosis import build_config, train_one  # noqa: E402

BATCH = {"ETTh1": 32, "ETTh2": 32, "ETTm1": 64, "ETTm2": 128, "Weather": 32}
LR = {"ETTh1": 5e-4, "ETTh2": 1e-4, "ETTm1": 5e-4, "ETTm2": 5e-4, "Weather": 5e-4}
FC = {"ETTh1": 0.1, "ETTh2": 0.1, "ETTm1": 0.2, "ETTm2": 0.1, "Weather": 0.1}
K = {"ETTh1": (2, 1), "ETTh2": (4, 2), "ETTm1": (4, 2), "ETTm2": (4, 2), "Weather": (4, 2)}


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a.ravel())).astype(float)
    rb = np.argsort(np.argsort(b.ravel())).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=["ETTh1", "ETTm1"])
    ap.add_argument("--L", type=int, default=512)
    ap.add_argument("--H", type=int, default=96)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--out", default="results/tables/mask_drift_probe.md")
    a = ap.parse_args()

    rows, js = [], {}
    for ds in a.datasets:
        win = load(LoadSpec(ds, seq_len=a.L, pred_len=a.H, max_train=None, max_eval=300))
        S = win["test"]
        x = np.asarray(S["x"][0 : min(a.n, len(S["x"]))], dtype=np.float32).transpose(0, 2, 1)

        m0 = build(ds, a.L, a.H, seed=a.seed)
        p0 = prob(m0, x)

        cfg = build_config(win["meta"]["channels"], a.L, a.H, K[ds][0])
        for k, v in OFFICIAL[ds].items():
            setattr(cfg, k, v)
        cfg.k = K[ds][1]
        cfg.fc_dropout = FC[ds]
        cfg.factor = 3
        cfg.hidden_size = max(32, cfg.d_model // 4)
        cfg.seed = a.seed
        t0 = time.time()
        model, _ = train_one("duet", cfg, win, a.epochs, BATCH[ds], LR[ds], a.seed,
                             patience=5, loss="mae", val_batch=256, lradj="type1")
        model.to("cpu").eval()   # 探针在 CPU 上算 p，避免与训练设备混淆
        p1 = prob(model, x)
        # A 本身动了多少（p 不动可能是"A 也没动"，也可能是"A 动了但 p 对此不敏感"，
        # 这两种解释对论文的含义完全不同，必须分开量）
        A0 = m0.mask_generator.A.detach().cpu()
        A1 = model.mask_generator.A.detach().cpu()
        dA = float((A1 - A0).abs().max()) / float(A0.abs().max())
        cosA = float(torch.nn.functional.cosine_similarity(
            A0.ravel(), A1.ravel(), dim=0))

        C = x.shape[1]
        off = ~np.eye(C, dtype=bool)
        a0, a1 = p0[:, off].ravel(), p1[:, off].ravel()
        rows.append(dict(dataset=ds, C=C,
                         p_init=float(p0[:, off].mean()), p_trained=float(p1[:, off].mean()),
                         d_dens=(float(p1[:, off].mean()) - float(p0[:, off].mean()))
                         / float(p0[:, off].mean()) * 100,
                         pearson=float(np.corrcoef(a0, a1)[0, 1]),
                         spearman_mean=spearman(p0.mean(0)[off], p1.mean(0)[off]),
                         dA_rel=dA, cos_A=cosA, epochs=int(a.epochs),
                         train_s=round(time.time() - t0, 1)))
        js[ds] = rows[-1]
        r = rows[-1]
        print(f"{ds:9s} p̄ {r['p_init']:.4f} → {r['p_trained']:.4f} ({r['d_dens']:+.2f}%)  "
              f"元素相关 {r['pearson']:+.3f}  均值谱 Spearman {r['spearman_mean']:+.3f}  "
              f"|ΔA|max/|A|max {r['dA_rel']:.2%}  cos(A0,A1) {r['cos_A']:.4f}  ({r['train_s']}s)",
              flush=True)

    lines = ["# 训练把 CCM 的 p 改了多少", "",
             f"同 seed、同批测试窗（n≤{a.n}），{a.epochs} 轮官方超参。", "",
             "| 数据集 | C | p̄ 初始化 | p̄ 训练后 | Δ密度 | p 逐元素 Pearson | 均值谱 Spearman | \\|ΔA\\|max/\\|A\\|max | cos(A₀,A₁) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['dataset']} | {r['C']} | {r['p_init']:.4f} | {r['p_trained']:.4f} | "
                     f"{r['d_dens']:+.2f}% | **{r['pearson']:+.3f}** | {r['spearman_mean']:+.3f} | "
                     f"{r['dA_rel']:.2%} | {r['cos_A']:.4f} |")
    lines += ["", "读法：密度几乎不动 ⟹ 掩码的工作点由 `A` 的初始化决定；",
              "逐元素相关若接近 0，则逐窗的 p 形状被训练改写，但改写后的形状在精度上无可测贡献（见 N4c）。"]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    open(os.path.splitext(a.out)[0] + ".json", "w", encoding="utf-8").write(
        json.dumps(js, indent=2, ensure_ascii=False))
    print(f"\n写入 {a.out}")


if __name__ == "__main__":
    main()
