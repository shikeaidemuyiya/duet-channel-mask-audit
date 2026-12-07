"""
路由器探针：DUET 的门控到底能不能识别机制？

动机
----
L0 的效果完全取决于 z 是否真的携带机制信息。预实验里门控准确率只有 0.55（2 专家，
接近随机），导致 L0 学到的交互参数没有可用信号。必须先弄清这是"信息不可得"还是
"优化没找到"。

三件事
------
1. 可解码性：用线性判别从窗口特征预测真实机制，看信息是否在输入里（与模型无关）。
2. 专家是否分化：DUET 把专家权重初始化为 (1/seq_len)·1（DLinear 式均值滤波），
   两个专家起点完全相同；若梯度也相同，路由永远无法分化——这是 MoE 的对称破缺问题。
3. 换初始化是否可解：把专家改回标准初始化，看门控准确率是否上升。

用法
----
python probe_router.py --alpha 1 --epochs 100
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from coblock.l0_patch import DUETL0Model                      # noqa: E402
from experiments.run_l0_diagnosis import build_config, train_one, _perm_accuracy  # noqa: E402
from synth.generator import MechDataConfig, generate, make_windows  # noqa: E402


def linear_probe(X: np.ndarray, y: np.ndarray, K: int, seed: int = 0) -> float:
    """闭式最小二乘 + 置换匹配的线性探针（不依赖 sklearn）。"""
    N, L, C = X.shape
    # 逐"通道×窗口"样本：用该通道自身的谱特征预测该通道此刻的机制
    F = np.abs(np.fft.rfft(X, axis=1))[:, :8, :]         # [N, 8, C]
    feat = F.transpose(0, 2, 1).reshape(N * C, -1)       # [N*C, 8]
    lab = y.reshape(-1)                                  # [N*C]
    mu, sd = feat.mean(0), feat.std(0) + 1e-8
    feat = (feat - mu) / sd
    A = np.c_[feat, np.ones(len(feat))]
    Y = np.eye(K)[lab]                                   # [N*C, K]
    n = len(A); tr = int(n * 0.7)
    y = lab
    W = np.linalg.lstsq(A[:tr], Y[:tr], rcond=None)[0]
    pred = (A[tr:] @ W).argmax(1)
    return _perm_accuracy(pred, y[tr:], K)


def expert_divergence(model) -> float:
    """专家 Seasonal 权重的相对差异：0 表示完全同质。"""
    ws = [e.Linear_Seasonal.weight.detach().flatten() for e in model.cluster.experts]
    if len(ws) < 2:
        return 0.0
    d = []
    for i in range(len(ws)):
        for j in range(i + 1, len(ws)):
            d.append((ws[i] - ws[j]).norm() / (ws[i].norm() + 1e-8))
    return float(torch.tensor(d).mean())


def reinit_experts(model, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    for e in model.cluster.experts:
        for lin in (e.Linear_Seasonal, e.Linear_Trend):
            nn.init.kaiming_uniform_(lin.weight, a=math.sqrt(5), generator=g)
            if lin.bias is not None:
                nn.init.zeros_(lin.bias)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--n-train", type=int, default=8000)
    ap.add_argument("--experts", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    d = generate(MechDataConfig(T=30000, C=24, K=2, L=96, H=12,
                                alpha=a.alpha, beta=1.0, seed=a.seed))
    win = make_windows(d["x"], d["regime"], 96, 12, n_train=a.n_train,
                       n_val=2000, n_test=2000, seed=a.seed)
    cfg = build_config(24, 96, 12, a.experts)

    probe = linear_probe(win["test"]["x"], win["test"]["regime"], 2)
    print(f"[线性探针] 从窗口谱特征预测真实机制，准确率 = {probe:.3f}"
          f"（信息{'可得' if probe > 0.8 else '不足'}）", flush=True)

    for init in ("ones", "default"):
        torch.manual_seed(a.seed)
        model = DUETL0Model(cfg, mask_mode="duet")
        if init == "default":
            reinit_experts(model)
        div0 = expert_divergence(model)
        model, val = train_one("duet", cfg, win, a.epochs, 128, 1e-3, a.seed, 15)
        zs, ts = [], []
        dev = next(model.parameters()).device
        with torch.no_grad():
            for i in range(0, len(win["test"]["x"]), 256):
                xb = torch.from_numpy(win["test"]["x"][i:i + 256]).to(dev)
                model(xb)
                zs.append(model.last_z.argmax(-1).cpu().numpy())
                ts.append(win["test"]["regime"][i:i + 256])
        z = np.concatenate(zs); t = np.concatenate(ts)
        acc = _perm_accuracy(z, t, 2)
        usage = np.bincount(z.ravel(), minlength=a.experts)
        print(f"[{init:>7} 初始化] val={val:.4f} | 门控准确率 {acc:.3f} | "
              f"专家相对差异 {div0:.3f} -> {expert_divergence(model):.3f} | "
              f"专家使用 {usage.tolist()}", flush=True)


if __name__ == "__main__":
    main()
