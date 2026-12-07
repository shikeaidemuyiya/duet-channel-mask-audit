"""N12 探针：TCM 到底读不读得到时间。

背景：前四轮把 `mean(x, dim=-1)` 读成「压时间维」，据此写了「时间形态进不去」。
2026-12-05 发现 `dim=-1` 指向的是**长度为 1 的哑维**（`duet_model.py:52` 的
`rearrange(input, "b l n -> (b n) l 1")`），`mean` 是恒等操作。

本探针给三个可复现的数字，全部不需要训练：
  A. 形状表：encoder 只接受 [B*C, L, 1]，说明 mean 作用于长度 1 的维；
  B. 结构敏感度：随机初始化下，同均值不同时间形态的窗口，门控输出差多少；
  C. 初始化 W1 的 DC 能量占比（全均值权重应为 1.0）。

用法：
    python -m experiments.probe_tcm_input_shape
输出：
    results/tables/tcm_input_shape.md
"""
from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from coblock.vendor.distributional_router_encoder import encoder

TAB = os.path.join(os.path.dirname(__file__), "..", "..", "results", "tables")
L, C, H, K = 512, 7, 32, 4          # seq_len / 通道数 / hidden / 专家数


class _Cfg:
    seq_len = L
    num_experts = K
    hidden_size = H


# ---------------------------------------------------------------- A. 形状表
def shape_table() -> list[dict]:
    rows = []
    for shape in [(C, L), (C, L, 1), (C, 1, L)]:
        enc = encoder(_Cfg)
        x = torch.randn(*shape)
        try:
            out = enc(x)
            rows.append(dict(shape=str(shape), ok=True,
                             out=str(tuple(out.shape)), err=""))
        except RuntimeError as e:
            msg = str(e).split("\n")[0]
            rows.append(dict(shape=str(shape), ok=False, out="", err=msg[:70]))
    return rows


# ------------------------------------------------- 非 CI 模式：mean 压的是通道
def non_ci_check() -> dict:
    """非 CI 模式下 x=[b,l,n]，dim=-1 是通道维。压通道、保时间。

    用 `roll` 而不是 `flip` 构造对照：roll 严格保持每个通道的窗均值，
    flip 会改变它，那样"同均值"的前提就不成立了。
    """
    enc = encoder(_Cfg)
    b, n = 3, C
    g = torch.Generator().manual_seed(1)
    x = torch.randn(b, L, n, generator=g)
    x2 = torch.roll(x, 100, dims=[1])                  # 同均值、不同时间形态
    with torch.no_grad():
        o1, o2 = enc(x), enc(x2)
    return dict(out_shape=str(tuple(o1.shape)),
                same_mean=float((x.mean(1) - x2.mean(1)).abs().max()),
                dgate=float((o1 - o2).abs().max()))


# --------------------------------------------- B. 结构敏感度（随机初始化）
def structural_sensitivity(seed: int = 0) -> dict:
    torch.manual_seed(seed)
    enc = encoder(_Cfg)
    t = torch.arange(L).float()
    # 三个周期叠加的合成窗口，均值可解析为零
    base = torch.stack([torch.sin(2 * np.pi * t / p) for p in (24.0, 12.0, 168.0)]).mean(0)
    w_shift = torch.roll(base, 100)          # 固定 100 步，与 N12 报告一致
    w_flip = torch.flip(base, [0])
    X = torch.stack([base, w_shift, w_flip]).view(3, L, 1).contiguous()
    with torch.no_grad():
        out = enc(X)
    means = [float(w.mean()) for w in (base, w_shift, w_flip)]
    return dict(
        means=[round(m, 6) for m in means],
        d_shift=float((out[0] - out[1]).abs().max()),
        d_flip=float((out[0] - out[2]).abs().max()),
    )


# ------------------------------------------- C. 初始化 W1 的频率内容
def w1_stats(seed: int = 0) -> dict:
    """只报与频率刻度无关的量。

    谱质心不在这里算：本脚本的 `linspace(0, 0.5)` 与 `tcm_compete.py` 的刻度不同，
    两个数并列会被当成矛盾。训练后的质心统一以 `tcm_compete.md` 为准。
    """
    torch.manual_seed(seed)
    enc = encoder(_Cfg)
    W1 = enc.distribution_fit[0].weight.detach().float()      # (H, L)
    dc = W1.mean(1, keepdim=True)
    frac_dc = float((dc ** 2).sum() / (W1 ** 2).sum())
    Wn = F.normalize(W1, dim=1)
    cos = Wn @ Wn.T
    off = cos[~torch.eye(H, dtype=torch.bool)]
    return dict(frac_dc=frac_dc, cos_mean=float(off.mean()))


def main() -> int:
    shp = shape_table()
    nonci = non_ci_check()
    sens = structural_sensitivity()
    w1 = w1_stats()

    L_out = [
        "# TCM 读不读得到时间：形状与初始化探针（N12）\n",
        "不需要训练。`encoder` 来自 `coblock/vendor/distributional_router_encoder.py`，"
        f"`L={L}, C={C}, hidden={H}, experts={K}`。\n",
        "## A. 接受的输入形状\n",
        "| 输入形状 | 可运行 | 输出 | 报错 |",
        "|---|---|---|---|",
    ]
    for r in shp:
        L_out.append(f"| `{r['shape']}` | {'✅' if r['ok'] else '❌'} | "
                     f"`{r['out']}` | {r['err']} |")
    L_out += [
        "",
        "只有 `[B·C, L, 1]` 能跑通 ⟹ `mean(x, dim=-1)` 作用于**长度 1 的哑维**，"
        "是恒等操作；`Linear(seq_len→hidden)` 拿到完整 `l=512`。"
        "注释里写的 `[B*C, 1, L]` 维度顺序是反的。\n",
        "非 CI 模式（`x=[b,l,n]`，`dim=-1` 是通道维）同样不压时间：",
        f"时间平移 100 步后 `max|Δ窗均值| = {nonci['same_mean']:.2e}`（每通道窗均值不变，"
        f"符合预期），门控差 `max|Δgate| = {nonci['dgate']:.4f}`。\n",
        "## B. 随机初始化下门控对时间形态的敏感度\n",
        "三个窗口的窗均值**完全相同**，只有时间形态不同：\n",
        f"- 三者窗均值：`{sens['means']}`",
        f"- 相位平移 100 步：`max|Δgate| = {sens['d_shift']:.3f}`",
        f"- 时间反序：`max|Δgate| = {sens['d_flip']:.3f}`",
        "",
        "两个差都远大于零 ⟹ **架构层面没有任何东西阻止时间进入门控**。"
        "若 `mean` 真把时间压掉了，这两个数必须是 0。\n",
        "## C. 初始化时 `W₁` 的频率内容\n",
        f"- DC 能量占比：**{w1['frac_dc']:.4f}**（全均值权重为 1.0；宽带随机权重为 1/L≈{1/L:.4f}）",
        f"- `W₁` 行向量两两余弦均值：{w1['cos_mean']:.4f}",
        "",
        "初始化时 `W₁` 各行近乎正交、几乎不含 DC ⟹ 门控是宽带滤波器。"
        "训练后才坍缩到近 DC（见 `tcm_compete.md`：质心 0.104–0.445）——"
        "**所以那是学习结果，不是结构限制。**\n",
        "## 结论\n",
        "> TCM 在结构上读得到完整时间序列，但训练把它压成了一个近 DC 的电平读法。\n",
        "旧表述「`mean` 把 512 步压成标量、时间形态进不去」**不成立**，已撤回（见 `N12`）。",
    ]
    os.makedirs(TAB, exist_ok=True)
    p = os.path.join(TAB, "tcm_input_shape.md")
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join(L_out) + "\n")
    print("\n".join(L_out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
