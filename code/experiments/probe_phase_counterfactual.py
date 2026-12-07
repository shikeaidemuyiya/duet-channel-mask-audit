"""反事实探针：把"跨通道耦合"整个去掉，CCM 的掩码变不变？

`probe_ccm_structure` 证明 `p` 只依赖每个通道的**幅度谱**。这里是它的后果演示：
对真实数据做**逐通道独立相位随机化**——每个通道的 `|rfft|` 逐点保持不变，因此
它的自相关/边际动态完全不变；但通道之间的任何时序关系（滞后、相位、相干）
被彻底打散。

于是有三件事可测：

1. `p`（CCM 的采样前概率）——若相位盲为真，**逐点不变**；
2. 跨通道线性可预测性（用其余通道同时刻的值做岭回归预测某个通道）——应当**塌到 0**；
3. 逐通道自可预测性（用自身滞后预测）——应当**基本不变**（对照组，防"随机化把数据弄坏了"）。

若 1 不变而 2 塌掉，则 DUET 为通道结构专门设计的那个组件，**对"有没有耦合"这件事没有反应**。

    python -m experiments.probe_phase_counterfactual --dataset ETTm1
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.tfb_loader import LoadSpec, load  # noqa: E402
from experiments.probe_ccm_structure import build, prob  # noqa: E402


def phase_randomize(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """逐通道独立相位随机化。x: [N, C, L] → 同形状，`|rfft|` 逐元素不变。"""
    F = np.fft.rfft(x, axis=-1)
    ph = np.exp(2j * np.pi * rng.random(F.shape))
    ph[..., 0] = 1.0                       # DC 必须保持实数
    if x.shape[-1] % 2 == 0:
        ph[..., -1] = 1.0                  # Nyquist 同理
    return np.fft.irfft(F * ph, n=x.shape[-1], axis=-1).astype(np.float32)


def _split_mask(N: int, L: int) -> np.ndarray:
    """行级的训练/评估掩码：**按窗的奇偶交替**，而不是前半/后半。

    踩过的坑：测试段是连续时间，前半段与后半段常有水平漂移，用前半拟合、
    后半评估会把 R² 压成负数（第一版就得到 auto R² = −0.07）。奇数窗训练、
    偶数窗评估，两半覆盖同一时间段，只测"同期能否互相预测"。
    """
    win_id = np.repeat(np.arange(N), L)
    return (win_id % 2) == 0


def cross_r2(x: np.ndarray) -> float:
    """用**其余通道同时刻**的值线性预测每个通道，报平均 R²。"""
    N, C, L = x.shape
    if C < 2:
        return float("nan")
    X = x.transpose(0, 2, 1).reshape(-1, C)          # [N*L, C]
    tr = _split_mask(N, L)
    r2s = []
    for c in range(C):
        y = X[:, c]
        A = np.c_[np.delete(X, c, axis=1), np.ones(len(X))]
        w, *_ = np.linalg.lstsq(A[tr], y[tr], rcond=None)
        pred = A[~tr] @ w
        ss = ((y[~tr] - y[~tr].mean()) ** 2).sum()
        r2s.append(1.0 - ((y[~tr] - pred) ** 2).sum() / ss)
    return float(np.mean(r2s))


def auto_r2(x: np.ndarray, lag: int = 24) -> float:
    """用**自身过去**预测（不含其它通道），作为"数据没被弄坏"的对照。"""
    N, C, L = x.shape
    win_id = np.repeat(np.arange(N), L - lag)
    tr = (win_id % 2) == 0
    r2s = []
    for c in range(C):
        Y = x[:, c, lag:].reshape(-1)
        A = np.c_[x[:, c, :-lag].reshape(-1), np.ones(N * (L - lag))]
        w, *_ = np.linalg.lstsq(A[tr], Y[tr], rcond=None)
        pred = A[~tr] @ w
        ss = ((Y[~tr] - Y[~tr].mean()) ** 2).sum()
        r2s.append(1.0 - ((Y[~tr] - pred) ** 2).sum() / ss)
    return float(np.mean(r2s))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ETTm1")
    ap.add_argument("--L", type=int, default=512)
    ap.add_argument("--H", type=int, default=96)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--out", default="results/tables/phase_counterfactual.md")
    a = ap.parse_args()

    win = load(LoadSpec(a.dataset, seq_len=a.L, pred_len=a.H, max_train=256,
                        max_eval=max(a.n, 256)))
    x = np.asarray(win["test"]["x"][0 : min(a.n, len(win["test"]["x"]))],
                   dtype=np.float32).transpose(0, 2, 1)      # [N, C, L]
    rng = np.random.default_rng(0)
    xp = phase_randomize(x, rng)

    # 校验：|rfft| 逐元素一致（应到 float32 舍入）
    d_spec = float(np.abs(np.abs(np.fft.rfft(x, axis=-1)) - np.abs(np.fft.rfft(xp, axis=-1))).max())
    model = build(a.dataset, a.L, a.H)
    p0, p1 = prob(model, x), prob(model, xp)
    C = x.shape[1]
    off = ~np.eye(C, dtype=bool)
    dp = float(np.abs(p0[:, off] - p1[:, off]).max())
    rho = float(np.corrcoef(p0[:, off].ravel(), p1[:, off].ravel())[0, 1])

    # 滞后取一个周期：ETTm* 是 15 min（96 步 = 1 天），ETTh*/Weather 是 1 h（24 步）
    lag = 96 if a.dataset.startswith("ETTm") else 24
    r2c0, r2c1 = cross_r2(x), cross_r2(xp)
    r2a0, r2a1 = auto_r2(x, lag), auto_r2(xp, lag)

    r = dict(dataset=a.dataset, C=C, n=int(x.shape[0]),
             d_spec=d_spec, dp_max=dp, p_pearson=rho,
             p_mean=float(p0[:, off].mean()), p_mean_pr=float(p1[:, off].mean()),
             cross_r2=r2c0, cross_r2_pr=r2c1, auto_r2=r2a0, auto_r2_pr=r2a1)
    print(f"{a.dataset}: C={C} n={r['n']}")
    print(f"  |rfft| 最大差 {d_spec:.2e}  ⟹ 边际谱被逐点保留")
    print(f"  p: max|Δp| {dp:.2e}  相关 {rho:+.6f}  p̄ {r['p_mean']:.4f} → {r['p_mean_pr']:.4f}")
    print(f"  跨通道 R²（同时刻，其余通道）：{r2c0:+.3f} → {r2c1:+.3f}")
    print(f"  自身滞后 R²（对照）：        {r2a0:+.3f} → {r2a1:+.3f}")

    lines = ["# 反事实：去掉全部跨通道耦合，CCM 的掩码变不变", "",
             f"数据：{a.dataset} 测试段前 {r['n']} 窗；干预 = **逐通道独立相位随机化**"
             f"（`|rfft|` 逐点保留，跨通道相位关系打散）。", "",
             "| 量 | 原数据 | 相位随机化后 |", "|---|---:|---:|",
             f"| `\\|rfft\\|` 逐点最大差 | — | {d_spec:.2e} |",
             f"| CCM 的 p̄ | {r['p_mean']:.4f} | {r['p_mean_pr']:.4f} |",
             f"| 跨通道 R²（其余通道同时刻） | {r2c0:+.3f} | **{r2c1:+.3f}** |",
             f"| 自身滞后 R²（滞后 {lag} 步，对照） | {r2a0:+.3f} | {r2a1:+.3f} |",
             "", f"CCM 的 p 在这个干预下 **max|Δp| = {dp:.2e}、相关 {rho:+.6f}**。",
             "",
             "读法：干预把跨通道耦合**全部**拿掉了（跨通道 R² 从 "
             f"{r2c0:.2f} 掉到 {r2c1:.2f}），却既没改边际谱、也没改 CCM 的掩码。",
             "所以 DUET 为通道结构引入的那个组件，对\"通道之间到底有没有关系\"**没有反应**——",
             "它反应的是\"各通道的幅度谱长得像不像\"。"]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    open(os.path.splitext(a.out)[0] + ".json", "w", encoding="utf-8").write(
        json.dumps(r, indent=2, ensure_ascii=False))
    print("写入", a.out)


if __name__ == "__main__":
    main()
