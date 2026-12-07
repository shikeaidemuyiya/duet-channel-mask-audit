"""为什么 0.92 的真路由器不如 0.88 的"真值+随机翻转"？——错的是"对"，不是"点"。

背景
----
L1b 的准确率阶梯是用"真值 + 逐通道独立翻转"标定的，得到"门槛 0.95"。
按那条曲线，0.92 应当值 ~1 点。但把多尺度路由器（0.92）冻结后注入，
IG = −0.31%，连安慰剂（−0.07%）都不如。

矛盾出在度量的对象上：
掩码只用 (z_i, z_j) 的**关系**，即"i 与 j 是否同一机制"，而不是 z_i 本身的标签。
所以真正进入模型的是**对级错误率**（把 same 判成 different，或反之），
而不是点级准确率。两者在独立翻转下有固定换算，但对"真实路由器"不成立——
它在机制切换的窗里会**同时**判错好几个通道，错误在通道间正相关，
于是同样的点级准确率对应高得多的对级错误率。

本脚本把这件事量化：
    point_acc      逐 (窗, 通道) 标签准确率
    pair_err       (i,j) 对的"同/不同"判错率
    两者对同一批数据、同一个路由器，与 oracle+独立翻转在**匹配准确率**下对比。

用法
----
python probe_pair_error.py --alpha 1 --seeds 1 2 3
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from itertools import permutations

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from coblock.mech_router import MechRouter                        # noqa: E402
from synth.generator import MechDataConfig, generate, make_windows  # noqa: E402


def pair_err(pred: np.ndarray, true: np.ndarray) -> float:
    """pred/true: [N, C] 整数标签。返回 (i,j) 对"同/不同"判错的比例。"""
    N, C = true.shape
    iu = np.triu_indices(C, 1)
    t = true[:, iu[0]] == true[:, iu[1]]
    p = pred[:, iu[0]] == pred[:, iu[1]]
    return float((t != p).mean()), float(t.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--tail", type=int, default=16)
    ap.add_argument("--scales", default="8,16,32")
    ap.add_argument("--ckpt", default="../../results/ckpt/ms_s{seed}.pt")
    ap.add_argument("--flips", type=int, nargs="+", default=[12, 5],
                    help="与路由器匹配准确率的独立翻转百分比（模拟 oracle+噪声）")
    ap.add_argument("--out", default="../../results/logs/pair_error.jsonl")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    scales = tuple(int(v) for v in a.scales.split(","))
    rows = []
    for seed in a.seeds:
        d = generate(MechDataConfig(T=30000, C=24, K=2, L=96, H=12,
                                    alpha=a.alpha, beta=1.0, seed=seed))
        w = make_windows(d["x"], d["regime"], 96, 12,
                         n_train=8000, n_val=1000, n_test=2000, seed=seed)
        yte = w["test"]["regime"]
        ck = os.path.join(HERE, a.ckpt.format(seed=seed))
        sd = torch.load(ck, map_location=dev)
        router = MechRouter(num_experts=2, tail=max(scales), scales=scales).to(dev)
        router.load_state_dict(sd["state_dict"])
        router.eval()

        X = torch.from_numpy(w["test"]["x"]).to(dev)
        preds = []
        with torch.no_grad():
            for i in range(0, len(X), 512):
                z, _ = router(X[i:i + 512])
                preds.append(z.argmax(-1).cpu())
        pred = torch.cat(preds).numpy()
        perm = max(permutations(range(2)),
                   key=lambda p: float((np.array(p)[pred] == yte).mean()))
        pred = np.array(perm)[pred]

        pt = float((pred == yte).mean())
        pe_router, same_frac = pair_err(pred, yte)
        # 与路由器**点级准确率相同**的独立翻转：perr = 2p(1−p) 是"同/不同"判错的解析值
        p = 1 - pt
        pe_indep = 2 * p * (1 - p)

        # 直接验证：对真值做同比例的独立翻转，实测对级错误率
        rng = np.random.default_rng(seed)
        flips = {}
        for q in a.flips:
            flip = rng.random(yte.shape) < q / 100
            yq = np.where(flip, 1 - yte, yte)
            flips[q] = (float((yq == yte).mean()), pair_err(yq, yte)[0])

        rows.append(dict(alpha=a.alpha, seed=seed, point_acc=pt, pair_err=pe_router,
                         same_frac=same_frac, pair_err_if_independent=pe_indep,
                         flips={str(k): v for k, v in flips.items()}))
        print(f"seed={seed}: 点级准确率 {pt:.3f} | 对级错误率 {pe_router:.3f} "
              f"| 若同准确率的独立翻转，对级错误率应为 {pe_indep:.3f} "
              f"| 真实同机制对占比 {same_frac:.2f}", flush=True)
        for q, (acc, pe) in flips.items():
            print(f"    oracle+{q}% 独立翻转: 点级 {acc:.3f}, 对级 {pe:.3f}", flush=True)
        with open(os.path.join(HERE, a.out), "a", encoding="utf-8") as f:
            f.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")

    if rows:
        print("\n均值：点级 %.3f  对级(路由器) %.3f  对级(同准确率独立翻转) %.3f"
              % (np.mean([r["point_acc"] for r in rows]),
                 np.mean([r["pair_err"] for r in rows]),
                 np.mean([r["pair_err_if_independent"] for r in rows])))


if __name__ == "__main__":
    main()
