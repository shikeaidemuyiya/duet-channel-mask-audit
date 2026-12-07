"""推理归一化：Sinkhorn 均衡该不该在测试时继续用？

线索
----
路由器用 Sinkhorn 把打分矩阵变成"行和 1、列和 N/K"的软分配，这在**训练**时
是防塌缩的必要构造（没有它，紧凑度损失的全局最优解就是把所有样本映到同一原型）。
但它是**批级**算子：它假定每个原型在批内恰好占 N/K。

推理时这个假定未必成立。若真实机制占比是 45/55，强制 50/50 会把 5% 的样本
判到另一类——这一部分误差与"表征是否可分"完全无关，属于可以零成本修掉的错误。

做法
----
同一批权重，两种推理归一化各测一次：
    sinkhorn  与训练一致（现状）
    softmax   逐样本独立，不再假设批内占比（推理的常态做法）
只有当两者有差距时，才说明现状在推理阶段人为注入了错误的类先验。

用法
----
python probe_router_inference.py --alpha 1 --seeds 1 2 3 --tail 16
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


@torch.no_grad()
def infer(router: MechRouter, X: torch.Tensor, mode: str, chunk: int = 512):
    """返回 [N, C] 的硬标签；mode ∈ {sinkhorn, softmax}。"""
    router.eval()
    outs = []
    for i in range(0, len(X), chunk):
        xb = X[i:i + chunk].to(next(router.parameters()).device)
        B, L, C = xb.shape
        s = xb[:, -router.tail:, :].permute(0, 2, 1).reshape(B * C, router.tail)
        f = router.features(s)
        e = router.enc(f)
        d2 = torch.cdist(e, router.proto) ** 2
        scale = d2.mean().detach().clamp_min(1e-4)
        tau = router.log_tau.exp().clamp(0.02, 20.0)
        logits = -d2 / (tau * scale)
        if mode == "sinkhorn":
            from coblock.mech_router import sinkhorn
            q = sinkhorn(logits, router.K, iters=3)
        elif mode == "softmax":
            q = torch.softmax(logits, dim=1)
        else:
            raise ValueError(mode)
        outs.append(q.argmax(-1).view(B, C).cpu())
    return torch.cat(outs).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--tail", type=int, default=16)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--out", default="../../results/logs/router_infer.jsonl")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    for seed in a.seeds:
        d = generate(MechDataConfig(T=30000, C=24, K=2, L=96, H=12,
                                    alpha=a.alpha, beta=1.0, seed=seed))
        w = make_windows(d["x"], d["regime"], 96, 12,
                         n_train=8000, n_val=1000, n_test=2000, seed=seed)
        Xtr = torch.from_numpy(w["train"]["x"])
        Xte, yte = torch.from_numpy(w["test"]["x"]), w["test"]["regime"]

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

        res = {}
        for m in ("sinkhorn", "softmax"):
            pred = infer(router, Xte, m)
            res[m] = perm_acc(pred.reshape(-1), yte.reshape(-1), 2)

        # 逐类准确率：若两类差异很大，说明瓶颈是"某一机制的谱在窗内看不清"，
        # 而不是"两者都分不开"。生成器两机制的主频是 1/16 与 1/48 周期，
        # 16 步窗对后者只覆盖 1/3 个周期——这是可以算出来的，不是猜的。
        pred = infer(router, Xte, "softmax")
        perm = max(permutations(range(2)),
                   key=lambda pp: float((np.array(pp)[pred] == yte).mean()))
        pred = np.array(perm)[pred]
        per_cls = {int(k): float((pred[yte == k] == k).mean()) for k in (0, 1)
                   if (yte == k).any()}
        # 真实类占比：Sinkhorn 假定 0.5，差多少一眼可见
        frac0 = float((yte == 0).mean())
        rows.append(dict(alpha=a.alpha, seed=seed, tail=a.tail, frac0=frac0,
                         acc_sinkhorn=res["sinkhorn"], acc_softmax=res["softmax"],
                         per_cls=per_cls))
        print(f"seed={seed} tail={a.tail}: sinkhorn {res['sinkhorn']:.3f} | "
              f"softmax {res['softmax']:.3f} | 真值占比 {frac0:.3f} | "
              f"逐类 " + " / ".join(f"r{k}:{v:.3f}" for k, v in per_cls.items()),
              flush=True)
        with open(os.path.join(HERE, a.out), "a", encoding="utf-8") as f:
            f.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")

    if rows:
        print("\n均值： sinkhorn %.3f  softmax %.3f"
              % (np.mean([r["acc_sinkhorn"] for r in rows]),
                 np.mean([r["acc_softmax"] for r in rows])))


if __name__ == "__main__":
    main()
