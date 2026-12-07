"""§2.3 的收尾：ETTh1 门控为什么 R²≈0 —— 画 `y` vs `mean` 散点，别让审稿人以为回归没做好。

评审的判断：ETTh1 是 K=2、k=1，top-1 归一化把门控压成 0/1 指示，
因变量形状与 ETTm1/Weather（K=4、k=2 连续权重）不同，R² 不可跨数据集比。

本脚本只做一件事：把 ETTh1 的门控取值摊开，看它到底长什么样。
若 `y`（logit 差）分布接近双峰/饱和、且 `mean` 只在很窄的带上变化，
那 R²≈0 是"因变量本身没有连续变化"，不是"特征字典没做对"。

    python -m experiments.probe_tcm_etth1
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from data.tfb_loader import LoadSpec, load                        # noqa: E402
from experiments.probe_a_forward import OFFICIAL, build            # noqa: E402
from experiments.run_l0_diagnosis import train_one                 # noqa: E402

PROJECT = os.path.dirname(os.path.dirname(HERE))
FIG = os.path.join(PROJECT, "results", "figures")
TAB = os.path.join(PROJECT, "results", "tables")


def main() -> int:
    ds, seed, n_eval = "ETTh1", 1, 1200
    o = OFFICIAL[ds]
    win = load(LoadSpec(ds, seq_len=512, pred_len=96, max_eval=n_eval))
    C = win["meta"]["channels"]
    cfg = build(ds, seed, C=C)
    model, val = train_one("duet", cfg, win, 100, o["batch"], 5e-4, seed, 8,
                           verbose=False, use_oracle=False, noise_p=0.0, warmup=0,
                           router_ckpt=None, oracle_key="regime", plr_from=None,
                           loss="mae", val_batch=128, lradj="type1", freeze_mask=False)
    model.eval()
    dev = next(model.parameters()).device
    idx = win["test"]["idx"]
    X = np.ascontiguousarray(win["test"]["x"][np.arange(len(idx))])
    with torch.no_grad():
        xb = torch.from_numpy(X).to(dev)
        ci = xb.permute(0, 2, 1).reshape(-1, xb.shape[1], 1)
        logit = model.cluster.gate(ci).cpu().numpy().reshape(len(idx), C, -1)
    K = logit.shape[-1]
    y = (logit[..., 1] - logit[..., 0] if K == 2 else logit.mean(-1)).reshape(-1)
    mean = X.reshape(len(idx) * C, -1).mean(1)
    argmax = logit.argmax(-1).reshape(-1)

    sat = float((np.abs(y) > 5).mean())
    hard = float((np.abs(y) > 10).mean())
    rho = float(np.corrcoef(np.argsort(np.argsort(mean)),
                            np.argsort(np.argsort(y)))[0, 1])
    # 同一通道内的 y 变异（去掉"通道间偏置"后还剩多少可解释的东西）
    yc = y.reshape(len(idx), C)
    within = float((yc - yc.mean(1, keepdims=True)).std())
    between = float(yc.mean(1).std())

    os.makedirs(FIG, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
        ax[0].scatter(mean, y, s=1, alpha=0.15, c=argmax, cmap="coolwarm")
        ax[0].set_xlabel("window mean (standardized)")
        ax[0].set_ylabel("gate logit difference  y")
        ax[0].set_title(f"ETTh1: y vs mean  (Spearman {rho:+.3f})")
        ax[1].hist(y, bins=80, color="#555")
        ax[1].set_yscale("log")
        ax[1].set_xlabel("y")
        ax[1].set_title(f"y distribution  (|y|>5: {sat*100:.1f}%)")
        ax[2].bar(["between-channel", "within-channel"],
                  [between, within], color=["#888", "#c44"])
        ax[2].set_ylabel("sd of y")
        ax[2].set_title(f"val={val:.4f}")
        fig.tight_layout()
        p = os.path.join(FIG, "tcm_etth1_gate.png")
        fig.savefig(p, dpi=170)
        print("图 ->", p)
    except Exception as e:                       # 画图失败不影响数字
        print("画图跳过：", e)

    r = dict(dataset=ds, seed=seed, K=int(K), n=int(len(y)), val=float(val),
             y_sd=float(y.std()), sat_abs5=sat, hard_abs10=hard, spearman_mean=rho,
             y_within_channel_sd=within, y_between_channel_sd=between,
             argmax_share=[float((argmax == k).mean()) for k in range(K)])
    with open(os.path.join(TAB, "tcm_etth1_gate.json"), "w", encoding="utf-8") as f:
        json.dump(r, f, indent=1)
    print(json.dumps(r, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
