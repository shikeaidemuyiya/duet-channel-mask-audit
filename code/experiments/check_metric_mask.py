"""L1 掩码的数值断言，跑实验前必须先过。

1. 初始化等价：g=0、h=0 时，MetricMask 的 p 与 DUET 的 Mahalanobis_mask 逐元素相等。
   若不过，后面所有增益/损失都无法归因（"实现差异"与"方法差异"混在一起）。
   注意必须**复制同一个 A**，否则比的是两个随机矩阵。
2. 梯度可达：g/h 的入口要有非零梯度；U/V 被 h 门控，只需确认 h 一动就能拿到梯度。
3. 语义方向：w_sym>0 时"机制相同"的对 p 变大（更该保留），w_sym<0 时反过来。
"""

from __future__ import annotations

import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from coblock.l0_patch import MetricMask                       # noqa: E402
from coblock.vendor.masked_attention import Mahalanobis_mask  # noqa: E402

torch.manual_seed(0)
B, C, L, K = 3, 6, 96, 2
X = torch.randn(B, C, L)
base = Mahalanobis_mask(L)
p_ref = base.calculate_prob_distance(X)


def build(use_M: bool, **kw) -> MetricMask:
    m = MetricMask(L, K, use_M=use_M, **kw)
    with torch.no_grad():
        m.A.copy_(base.A)          # 同一个 A，才谈得上"逐元素相等"
    return m


print("== 1. 初始化等价 ==")
for use_M in (False, True):
    m = build(use_M)
    with torch.no_grad():
        p = m.forward(X, torch.rand(B, C, K))[:, 0]
    print(f"  use_M={use_M}: max|p−p_duet| = {(p - p_ref).abs().max():.3e}")

print("== 2. 梯度可达 ==")
m = build(True)
z = torch.softmax(torch.randn(B, C, K), dim=-1)
m.forward(X, z)[:, 0].sum().backward()
for name in ("w_sym", "w_lin", "b", "h_sym", "h_lin", "h_b"):
    print(f"  {name:6s} grad norm = {getattr(m, name).grad.norm():.3e}")
m.zero_grad()
with torch.no_grad():
    m.h_b.fill_(0.5)              # 把 M 通路打开，再看 U/V 是否有梯度
m.forward(X, z)[:, 0].sum().backward()
for name in ("U", "V"):
    g = getattr(m, name).grad
    print(f"  {name:6s} grad norm = {0.0 if g is None else g.norm():.3e}")

print("== 3. 语义方向（机制相同的对是否被保留）==")
# 注意：g 的**常数部分**会被 p 的 max 归一化精确抵消（inv 与 max 同比例缩放），
# 所以只有"跨对的变化"才有意义。测试必须让窗内机制异质。
m0 = build(False)
with torch.no_grad():
    p_none = m0.forward(X, None)[:, 0].mean(0)
zz = torch.zeros(B, C, K)
zz[:, : C // 2, 0] = 1.0
zz[:, C // 2 :, 1] = 1.0                 # 前一半机制 0、后一半机制 1
idx = torch.arange(C)
blk = (idx.unsqueeze(0) < C // 2) & (idx.unsqueeze(1) < C // 2)   # 同为机制 0 的对
off = ~torch.eye(C).bool()
blk = blk & off
for w in (2.0, 0.0, -2.0):
    m2 = build(False)
    with torch.no_grad():
        m2.w_sym[0].fill_(w)
    with torch.no_grad():
        p = m2.forward(X, zz)[:, 0].mean(0)
    print(f"  w_sym[0]={w:+.0f}: 同机制对内平均 p = {p[blk].mean():.4f} "
          f"(w=0 时 {p_none[blk].mean():.4f})  —— g 越大 p 越小")

print("== 4. 形状与范围 ==")
mask = build(True)(X, torch.softmax(torch.randn(B, C, K), dim=-1))
print("  mask", tuple(mask.shape), "∈", (float(mask.min()), float(mask.max())))
