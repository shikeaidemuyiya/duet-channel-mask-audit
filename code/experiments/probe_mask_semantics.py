"""
掩码语义探针：DUET 的门控到底在掐掉哪一类通道对？

问题
----
"有效耦合对被掐断"是个笼统指标。假设说的是更具体的一件事：
    当通道 i 与 j 此刻处于**不同机制**时，频域距离大，门控把这对掐掉——
    即使 i、j 之间的耦合是真实存在的。
于是要按 (是否真耦合) × (机制是否一致) 切成 2×2 四格，看保留率如何分布。

预期
----
DUET：跨机制格的有效对保留率明显低于同机制格。
L0(oracle)：两格差距缩小。
注意 α=0 时"跨机制格"为空，此表只在 α>0 时有意义。

用法
----
python probe_mask_semantics.py --alpha 1 --seed 1
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from coblock.l0_patch import DUETL0Model                      # noqa: E402
from experiments.run_l0_diagnosis import build_config, train_one  # noqa: E402
from synth.generator import MechDataConfig, generate, make_windows  # noqa: E402


def mask_semantics(model, win, W, num_experts, use_oracle):
    dev = next(model.parameters()).device
    test = win["test"]
    torch.manual_seed(999)
    stats = np.zeros((2, 2))      # [真耦合?, 机制一致?] -> 计数
    kept = np.zeros((2, 2))
    with torch.no_grad():
        for i in range(0, len(test["x"]), 256):
            xb = torch.from_numpy(test["x"][i : i + 256]).to(dev)
            if use_oracle:
                gb = torch.from_numpy(test["regime"][i : i + 256]).to(dev)
                model.oracle_z = torch.nn.functional.one_hot(gb, num_experts).float()
            model(xb)
            m = (model.mask_generator.last_mask[:, 0] > 0.5).float().cpu().numpy()
            r = test["regime"][i : i + 256]
            same = (r[:, :, None] == r[:, None, :])
            Wp = (W > 0)
            np.fill_diagonal(Wp, False)
            for a, cond in ((1, Wp), (0, ~Wp & ~np.eye(len(W), dtype=bool))):
                for b, mech in ((1, same), (0, ~same)):
                    sel = cond[None] & mech
                    stats[a, b] += sel.sum()
                    kept[a, b] += (m * sel).sum()
    model.oracle_z = None
    return kept / np.maximum(stats, 1), stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--experts", type=int, default=2)
    a = ap.parse_args()

    d = generate(MechDataConfig(T=30000, C=24, K=2, L=96, H=12,
                                alpha=a.alpha, beta=1.0, seed=a.seed))
    win = make_windows(d["x"], d["regime"], 96, 12, n_train=8000,
                       n_val=2000, n_test=2000, seed=a.seed)
    cfg = build_config(24, 96, 12, a.experts)

    print(f"α={a.alpha}  seed={a.seed}  逐对机制不一致率="
          f"{(d['regime'][:, :, None] != d['regime'][:, None, :]).mean():.3f}")
    print(f"{'臂':<12} {'耦合/同机制':>12} {'耦合/跨机制':>12} {'无耦合/同机制':>14} {'无耦合/跨机制':>14}")
    for mode, oracle in (("duet", False), ("l0_oracle", True)):
        model, _ = train_one(mode, cfg, win, a.epochs, 128, 1e-3, a.seed, 12,
                             use_oracle=oracle)
        rate, cnt = mask_semantics(model, win, d["W"], a.experts, oracle)
        print(f"{mode:<12} {rate[1,1]:>12.3f} {rate[1,0]:>12.3f} "
              f"{rate[0,1]:>14.3f} {rate[0,0]:>14.3f}")
        print(f"{'':<12} 计数 {int(cnt[1,1]):>7,} {int(cnt[1,0]):>11,} "
              f"{int(cnt[0,1]):>13,} {int(cnt[0,0]):>13,}")


if __name__ == "__main__":
    main()
