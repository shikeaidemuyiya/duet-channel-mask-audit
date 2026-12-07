"""模型侧的 `p` 与采样器的有效连边概率 `q(p)`（共用工装）。

为什么不用 `p_matrix`（`probe_graph_vs_spectrum`）了
--------------------------------------------------
那个 numpy 版用 Gram 形式 `n_i + n_j − 2 g_ij` 算平方距离，在近邻处两个大数相减，
有消去误差：ETTh1 上 `p̄` 高 0.035（0.3869 vs 模型 0.3517）。用它算孤立率会**系统性
低估**——正好和「采样器把 `p` 压成 `q`」造成的低估同向。既然要重报断连普查，就不能
再叠一层同向偏差。

这里直接调 vendor 的 `Mahalanobis_mask.calculate_prob_distance`（diff 形式
`A·(XF_i − XF_j)`），逐窗口循环，内存与通道数无关，且与 duet 训练时走的是同一段代码。

    from experiments.mask_p import p_model_windows, q_of
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "code"))

from coblock.vendor.masked_attention import Mahalanobis_mask   # noqa: E402
from data.tfb_loader import LoadSpec, load                      # noqa: E402


def p_model_windows(ds: str, seq_len: int = 512, n_win: int = 120,
                    a_mode: str = "identity") -> tuple[np.ndarray, np.ndarray]:
    """返回 `(p, idx)`：`p` 形如 (n_win, C, C)，`idx` 是取到的训练窗下标。

    `a_mode="identity"` 对应 `nop` 臂与 `p̄` 的既有口径（`A=I`）；
    `"randn"` 用于「`A` 内容无影响」的复核。
    """
    win = load(LoadSpec(ds, seq_len=seq_len, pred_len=96))
    x_all = np.asarray(win["train"]["x"], dtype=np.float64)      # (n, L, C)
    n = len(win["train"]["idx"])
    idx = np.unique(np.linspace(0, n - 1, min(n_win, n)).astype(int))
    C = x_all.shape[2]

    mh = Mahalanobis_mask(seq_len)
    with torch.no_grad():
        if a_mode == "identity":
            mh.A.copy_(torch.eye(seq_len // 2 + 1))
        elif a_mode == "randn":
            torch.manual_seed(0)
            mh.A.copy_(torch.randn_like(mh.A))
        else:
            raise ValueError(f"unknown a_mode: {a_mode}")

    p = np.empty((len(idx), C, C), dtype=np.float64)
    with torch.no_grad():
        for k, b in enumerate(idx):
            X = torch.from_numpy(np.ascontiguousarray(x_all[b].T))[None].float()   # (1,C,L)
            p[k] = mh.calculate_prob_distance(X)[0].double().numpy()
    return p, idx


def q_of(p: np.ndarray) -> np.ndarray:
    """采样器的有效概率：`q = p²/(p²+(1−p)²)`。

    推导：`bernoulli_gumbel_rsample` 把 `[logit p, −logit p]` 送进 `gumbel_softmax`，
    两项的 logit 都翻倍 ⟹ `P(mask=1) = sigmoid(2·logit p)`。对角元原样保留（随后
    一律按 `off-diagonal` 使用）。
    """
    p = np.asarray(p, dtype=np.float64)
    d = p * p
    return d / (d + (1.0 - p) ** 2)


_RSAMPLE = Mahalanobis_mask(2).bernoulli_gumbel_rsample   # 采样与 A 无关，借个实例即可


def rsample(p_tensor: torch.Tensor) -> torch.Tensor:
    """真实采样器（同一段 vendor 代码），输入 (b,C,C) 概率，输出 0/1 掩码。"""
    return _RSAMPLE(p_tensor.float())
