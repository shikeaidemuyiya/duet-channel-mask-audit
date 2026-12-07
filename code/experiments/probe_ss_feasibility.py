"""
A 阶段可行性探针：自监督机制识别的准确率上限在哪？

问题：L0 的 oracle 臂有稳定增益，但"学到的 z"没有增益，因为 DUET 路由器
      门控准确率只有 ~0.55。要修的是"用什么目标识别机制"。
      在写模块之前，先确定两件事：
        (1) 不用任何机制标签时，末端短窗能把机制分到多准（这是方法的容量上限）；
        (2) 这个上限是否随异步度 α 退化（若不退化，说明分辨率选对了）。

做法：完全无监督的 2-means（多种子取最优惯性），特征只用末端 p 步。
      这是"最笨的基线"，如果它就能到 0.85+，说明信号足够，值得做可学习版本；
      如果它只有 0.6，那么无论怎么设计网络都不该指望 0.85。

用法：python probe_ss_feasibility.py
"""

from __future__ import annotations

import os
import sys
from itertools import permutations

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from synth.generator import MechDataConfig, generate, make_windows  # noqa: E402


def kmeans2(X: np.ndarray, restarts: int = 6, iters: int = 40, seed: int = 0):
    """极简 2-means，返回 (标签, 惯性)。不引入 sklearn 依赖。"""
    rng = np.random.default_rng(seed)
    best = (None, np.inf)
    for _ in range(restarts):
        c = X[rng.choice(len(X), size=2, replace=False)]
        for _ in range(iters):
            d = ((X[:, None, :] - c[None]) ** 2).sum(-1)
            lab = d.argmin(1)
            newc = np.stack([X[lab == k].mean(0) if (lab == k).any() else c[k]
                             for k in range(2)])
            if np.allclose(newc, c):
                break
            c = newc
        d = ((X[:, None, :] - c[None]) ** 2).sum(-1)
        inertia = d.min(1).sum()
        if inertia < best[1]:
            best = (lab, inertia)
    return best


def perm_acc(pred: np.ndarray, true: np.ndarray) -> float:
    return max(float((np.array(p)[pred] == true).mean())
               for p in permutations(range(2)))


def feats(X: np.ndarray, mode: str, nbin: int = 8) -> np.ndarray:
    """X: [N, p, C] -> [N*C, d]，逐通道特征。"""
    N, p, C = X.shape
    if mode == "raw":
        F = X.transpose(0, 2, 1).reshape(N * C, p)
    elif mode == "fft":
        F = np.abs(np.fft.rfft(X, axis=1))[:, :nbin, :]
        F = F.transpose(0, 2, 1).reshape(N * C, -1)
    elif mode == "fft+ar":
        Sp = np.abs(np.fft.rfft(X, axis=1))[:, :nbin, :].transpose(0, 2, 1)
        a, b = X[:, :-1, :], X[:, 1:, :]                       # 滞后 1
        num = (a * b).sum(1)                                    # [N, C]
        den = (a * a).sum(1) + 1e-8
        ar1 = (num / den)[:, :, None]                           # [N, C, 1]
        var = X.var(1)[:, :, None]                              # [N, C, 1]
        F = np.concatenate([Sp, ar1, var], axis=2).reshape(N * C, -1)
    else:
        raise ValueError(mode)
    return F


def main():
    print(f"{'α':>4} {'p':>4} {'特征':<8} {'维度':>5} {'2-means 准确率':>14}")
    print("-" * 44)
    for alpha in [0.0, 0.5, 1.0]:
        d = generate(MechDataConfig(T=30000, C=24, K=2, L=96, H=12,
                                    alpha=alpha, beta=1.0, seed=1))
        w = make_windows(d["x"], d["regime"], 96, 12,
                         n_train=1, n_val=1, n_test=600, seed=1)
        X, y = w["test"]["x"], w["test"]["regime"].reshape(-1)
        for p in [8, 16, 24, 32]:
            for mode in ["raw", "fft", "fft+ar"]:
                F = feats(X[:, -p:, :], mode)
                F = (F - F.mean(0)) / (F.std(0) + 1e-8)
                lab, _ = kmeans2(F, seed=0)
                print(f"{alpha:>4} {p:>4} {mode:<8} {F.shape[1]:>5} "
                      f"{perm_acc(lab, y):>14.3f}", flush=True)
        print()


if __name__ == "__main__":
    main()
