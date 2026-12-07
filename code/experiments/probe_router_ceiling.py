"""路由器准确率的天花板：错误是不是全部来自"末端窗跨越切换点"的样本？

为什么问这个
------------
L1b 给出增益门槛在 0.95。自监督路由器停在 0.88–0.89，而且半监督微调
（1% 标注）几乎不动它（0.892 → 0.891）。若误差不是"目标函数不对"，
而是"信息不在窗内"，那么加标签、换损失都是白花力气，只能改表征或承认上限。

可证伪的假设
------------
机制真值的驻留期 dwell=192，末端窗长 p。
若某通道在最后 p 步内发生过切换，窗里就混着两种机制，标签（regime[t-1]）只描述
后半段——这类样本在信息上就是歧义的，任何路由器都拿不到。反之，未跨越切换的窗，
其谱形是单一的，应当几乎全对。

预测：
    acc | 窗内无切换  ≈ 1
    acc | 窗内有切换  ≈ 0（或至少远低于前者）
    总体 acc ≈ 1 − P(切换落在末端 p 步内)

若成立，则 p=16 的上限 ≈ 1 − 16/192 = 0.917，p=8 的上限 ≈ 0.958，
这解释了为什么 tail=8 的准确率不升反降（频点变少抵消了上限提高），
也说明"把 0.88 抬到 0.95"不是调参问题，是分辨率与频率分辨率之间的取舍。

用法
----
python probe_router_ceiling.py --alpha 1 --tail 16 --seeds 1 2 3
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


def perm_acc(pred, true, K):
    return max(float((np.array(p)[pred] == true).mean()) for p in permutations(range(K)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--tail", type=int, default=16)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--out", default="../../results/logs/router_ceiling.jsonl")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    for seed in a.seeds:
        d = generate(MechDataConfig(T=30000, C=24, K=2, L=96, H=12,
                                    alpha=a.alpha, beta=1.0, seed=seed))
        w = make_windows(d["x"], d["regime"], 96, 12,
                         n_train=8000, n_val=1000, n_test=2000, seed=seed)
        Xtr = torch.from_numpy(w["train"]["x"])
        Xte = torch.from_numpy(w["test"]["x"])
        reg_full = d["regime"]                       # [T, C] 逐步真值
        idx = w["test"]["idx"]
        yte = w["test"]["regime"]                    # [N, C] = regime[t-1]

        torch.manual_seed(seed)
        router = MechRouter(num_experts=2, tail=a.tail).to(dev)
        opt = torch.optim.Adam(router.parameters(), lr=a.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps)
        for _ in range(a.steps):
            router.train()
            b = torch.randint(0, len(Xtr), (a.batch,))
            _, loss = router(Xtr[b].to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()

        router.eval()
        with torch.no_grad():
            preds = []
            for i in range(0, len(Xte), 512):
                z, _ = router(Xte[i:i + 512].to(dev))
                preds.append(z.argmax(-1).cpu())
            pred = torch.cat(preds).numpy()          # [N, C]

        # 末端 tail 步内是否发生切换：窗覆盖 [t-L, t)，标签取 t-1 的机制
        straddle = np.zeros_like(yte, dtype=bool)
        for k, t in enumerate(idx):
            seg = reg_full[t - a.tail : t]           # [tail, C]
            straddle[k] = (seg != seg[-1]).any(0)

        # 第二层歧义：通道 i 的动力学里，邻居项带符号 s(r_i, r_j)。
        # 所以"我是什么机制"并不完全由我自己这条序列决定——邻居换机制时，
        # 我的谱形也会变。若如此，逐通道特征就存在**结构性**上限。
        Wn = d["W"] > 0
        np.fill_diagonal(Wn, False)
        nbr_diff = np.zeros_like(yte, dtype=bool)
        for k, t in enumerate(idx):
            r = reg_full[t - 1][None, :]              # [1, C] 当前机制
            diff = (r != r.T) & Wn                     # [C, C] 邻居与自己不同
            nbr_diff[k] = diff.any(1)

        K = 2
        perm = max(permutations(range(K)),
                   key=lambda p: float((np.array(p)[pred] == yte).mean()))
        pred = np.array(perm)[pred]
        ok = (pred == yte)
        acc = ok.mean()
        acc_clean = ok[~straddle].mean()
        acc_str = ok[straddle].mean()
        frac = straddle.mean()
        rows.append(dict(alpha=a.alpha, seed=seed, tail=a.tail, steps=a.steps,
                         acc=float(acc), acc_clean=float(acc_clean),
                         acc_straddle=float(acc_str), straddle_frac=float(frac),
                         ceil_est=float(1 - frac)))
        print(f"seed={seed} tail={a.tail}: acc={acc:.3f} "
              f"| 无切换 {acc_clean:.3f}（占 {1-frac:.2f}）"
              f"| 有切换 {acc_str:.3f}（占 {frac:.3f}）", flush=True)
        # 2x2：窗内是否跨越切换 × 邻居是否与自己机制不同
        for sd in (False, True):
            for nd in (False, True):
                m = (straddle == sd) & (nbr_diff == nd)
                if m.sum() > 20:
                    print(f"    窗内切换={int(sd)} 邻居不同={int(nd)}: "
                          f"acc={ok[m].mean():.3f}  占 {m.mean():.2f}", flush=True)
        rows[-1].update(dict(
            acc_nbr_same=float(ok[~nbr_diff].mean()),
            acc_nbr_diff=float(ok[nbr_diff].mean()),
            nbr_diff_frac=float(nbr_diff.mean()),
            acc_clean_nbr_same=float(ok[(~straddle) & (~nbr_diff)].mean()),
            acc_clean_nbr_diff=float(ok[(~straddle) & (nbr_diff)].mean()),
        ))
        with open(os.path.join(HERE, a.out), "a", encoding="utf-8") as f:
            f.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")

    if rows:
        print("\n均值： acc=%.3f  无切换=%.3f  有切换=%.3f  切换占比=%.3f  1-占比=%.3f"
              % (np.mean([r["acc"] for r in rows]),
                 np.mean([r["acc_clean"] for r in rows]),
                 np.mean([r["acc_straddle"] for r in rows]),
                 np.mean([r["straddle_frac"] for r in rows]),
                 np.mean([r["ceil_est"] for r in rows])))
        print("邻居不同：acc=%.3f（占 %.2f） vs 邻居全同：acc=%.3f（占 %.2f）"
              % (np.mean([r["acc_nbr_diff"] for r in rows]),
                 np.mean([r["nbr_diff_frac"] for r in rows]),
                 np.mean([r["acc_nbr_same"] for r in rows]),
                 1 - np.mean([r["nbr_diff_frac"] for r in rows])))
        print("仅在无切换的窗内：邻居全同 %.3f  邻居不同 %.3f"
              % (np.mean([r["acc_clean_nbr_same"] for r in rows]),
                 np.mean([r["acc_clean_nbr_diff"] for r in rows])))


if __name__ == "__main__":
    main()
