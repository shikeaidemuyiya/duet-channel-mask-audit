"""诊断：掩码唯一能"看到"的量是频域距离，它能区分的是同频/跨频还是同机制/跨机制？

为什么需要这个探针
------------------
L1f 的 B 组（主频与机制解耦）上，两种真值标签同时失效（+0.17% / +0.11%）。
最容易被误读成"数据变简单了所以没得赚"。这个探针直接量三件事：

  1. 频域距离区分"同机制对 vs 跨机制对"的 AUC；
  2. 频域距离区分"同频对 vs 跨频对"的 AUC；
  3. 同机制 与 同频 两个划分的一致率（P(同频|同机制) 与 P(同机制|同频)）。

若 A 组上 (1)≈(2) 且都高，而 B 组上 (1) 掉到 0.5、(2) 仍然高，
则"机制标签在 B 上失效"不是数据变简单，而是**掩码读不到机制信息**：
它只有频域距离这一个输入。

用法：python probe_freq_alignment.py --alpha 1 --beta 1 --seed 1
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from synth.generator import MechDataConfig, generate, make_windows   # noqa: E402


def auc(pos: np.ndarray, neg: np.ndarray, max_n: int = 200000, seed: int = 0) -> float:
    """AUC = P(随机正例的距离 < 随机负例的距离)，用 Mann-Whitney 的秩公式。

    注意方向：U 统计量算的是 P(pos > neg)，所以下面取 1 − U/(n1 n2)。
    第一次跑的时候忘了这一步，得到 0.274 这种"小于 0.5"的值，
    差点读成"同组对反而更远"——方向错了，结论就会整个反过来。
    """
    rng = np.random.default_rng(seed)
    if len(pos) > max_n:
        pos = rng.choice(pos, max_n, replace=False)
    if len(neg) > max_n:
        neg = rng.choice(neg, max_n, replace=False)
    x = np.concatenate([pos, neg])
    order = x.argsort()
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(1, len(x) + 1)
    # 平均秩处理并列
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    sum_rank = np.zeros(len(cnt))
    np.add.at(sum_rank, inv, ranks)
    ranks = (sum_rank / cnt)[inv]
    r1 = ranks[: len(pos)].sum()
    n1, n2 = len(pos), len(neg)
    u = (r1 - n1 * (n1 + 1) / 2) / (n1 * n2)      # P(pos > neg)
    return float(1.0 - u)                          # -> P(pos < neg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n-test", type=int, default=500)
    a = ap.parse_args()

    print(f"{'data':>8} | {'AUC(mech)':>9} | {'AUC(freq)':>9} | "
          f"{'P(sameF|sameM)':>14} | {'P(sameM|sameF)':>14} | pairs")
    for fb in ("regime", "channel"):
        d = generate(MechDataConfig(T=30000, C=24, K=2, L=96, H=12,
                                    alpha=a.alpha, beta=a.beta, seed=a.seed,
                                    freq_by=fb))
        w = make_windows(d["x"], d["regime"], 96, 12, n_train=1000, n_val=1000,
                         n_test=a.n_test, seed=a.seed, fgroup=d["fgroup"])
        X = w["test"]["x"]                       # [N, L, C]
        R = w["test"]["regime"]                  # [N, C]
        F = w["test"]["fgroup"]
        # 逐窗的频域幅度，再算每对的欧氏距离（掩码实际用的是 A 加权 Mahalanobis，
        # 这里用等权版本作代理：A 是一个固定的线性变换，不改变"能不能区分"这件事）
        XF = np.abs(np.fft.rfft(X, axis=1))      # [N, F, C]
        diff = XF[:, :, :, None] - XF[:, :, None, :]     # [N, F, C, C]
        dist = np.sqrt((diff ** 2).sum(1))               # [N, C, C]

        iu = np.triu_indices(R.shape[1], k=1)
        same_m = (R[:, :, None] == R[:, None, :])[:, iu[0], iu[1]]
        same_f = (F[:, :, None] == F[:, None, :])[:, iu[0], iu[1]]
        dd = dist[:, iu[0], iu[1]]

        dm, df = dd.ravel(), dd.ravel()
        sm, sf = same_m.ravel(), same_f.ravel()
        auc_m = auc(dm[sm], dm[~sm])
        auc_f = auc(df[sf], df[~sf])
        p_f_given_m = float((sf & sm).sum() / max(sm.sum(), 1))
        p_m_given_f = float((sf & sm).sum() / max(sf.sum(), 1))
        print(f"{fb:>8} | {auc_m:9.3f} | {auc_f:9.3f} | {p_f_given_m:14.3f} | "
              f"{p_m_given_f:14.3f} | {int(sm.sum())}/{int(sf.sum())}")

    print("\n读法：AUC=0.5 表示该划分在频域距离上完全不可分（掩码读不到）；"
          "\n      一致率=1.0 表示两个划分是同一件事（此时两种标签必然等价）。")


if __name__ == "__main__":
    main()
