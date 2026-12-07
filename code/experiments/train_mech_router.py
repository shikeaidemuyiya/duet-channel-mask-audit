"""
隔离测试：只训练 MechRouter，不接 DUET。

这一步的目的不是看误差，而是看一个数：**门控准确率**。
判据（A 阶段预设，先定量后开跑，避免事后调整）：
    ≥ 0.85  -> 机制识别成立，可以接进掩码
    0.70~0.85 -> 边缘，需要换表征或加正则
    < 0.70   -> 自监督路线不成立，退 B 方案

用法：python train_mech_router.py --alpha 1 --steps 1500
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from itertools import permutations

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from coblock.mech_router import MechRouter                      # noqa: E402
from synth.generator import MechDataConfig, generate, make_windows  # noqa: E402


def perm_acc(pred: np.ndarray, true: np.ndarray, K: int) -> float:
    return max(float((np.array(p)[pred] == true).mean())
               for p in permutations(range(K)))


@torch.no_grad()
def evaluate(router: MechRouter, X: np.ndarray, y: np.ndarray, dev: str):
    router.eval()
    xb = torch.from_numpy(X).to(dev)
    z, _ = router(xb)
    q = z.mean(0)                                  # [C, K] 该批的通道占比（仅诊断）
    pred = z.argmax(-1).cpu().numpy().reshape(-1)
    acc = perm_acc(pred, y.reshape(-1), router.K)
    soft = z.cpu().numpy()                         # [N, C, K]
    return acc, np.asarray(soft.mean(axis=(0, 1))), q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--tail", type=int, default=16)
    # 半监督：给一小部分窗贴上机制标签，用已解置换的 CE 微调原型。
    # 动机（L1b）：增益的门槛在 0.95，而自监督停在 0.88。这条参数问的是
    # "把准确率抬到 0.95 需要多少标注"，即标注预算—收益曲线。
    ap.add_argument("--label-frac", type=float, default=0.0)
    ap.add_argument("--ft-steps", type=int, default=800)
    ap.add_argument("--ft-lr", type=float, default=3e-3)
    ap.add_argument("--ckpt", default="", help="保存路由器权重的路径（供主模型注入）")
    ap.add_argument("--scales", default="",
                    help="多尺度末端窗，逗号分隔，如 8,16,32；留空则等于 --tail 单尺度")
    ap.add_argument("--out", default="../../results/logs/mech_router.jsonl")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = os.path.join(HERE, a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)

    for seed in a.seeds:
        d = generate(MechDataConfig(T=30000, C=24, K=2, L=96, H=12,
                                    alpha=a.alpha, beta=1.0, seed=seed))
        w = make_windows(d["x"], d["regime"], 96, 12,
                         n_train=8000, n_val=1000, n_test=1500, seed=seed)
        Xtr = torch.from_numpy(w["train"]["x"])
        Xte, yte = w["test"]["x"], w["test"]["regime"]

        torch.manual_seed(seed)
        scales = tuple(int(v) for v in a.scales.split(",")) if a.scales else (a.tail,)
        router = MechRouter(num_experts=2, tail=max(scales), scales=scales).to(dev)
        opt = torch.optim.Adam(router.parameters(), lr=a.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps)

        # 判据：训练中途也在测，便于看出是否卡在塌缩
        for step in range(a.steps):
            router.train()
            idx = torch.randint(0, len(Xtr), (a.batch,))
            xb = Xtr[idx].to(dev)
            _, loss = router(xb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if (step + 1) % 500 == 0:
                acc, usage, _ = evaluate(router, Xte, yte, dev)
                print(f"  seed={seed} step={step+1:4d} loss={loss.item():+.4f} "
                      f"gate_acc={acc:.3f} usage={np.round(usage, 3)} "
                      f"tau={float(router.log_tau.exp()):.3f}", flush=True)

        acc, usage, _ = evaluate(router, Xte, yte, dev)
        acc_ss = acc

        # ---------------- 半监督微调（可选） ----------------
        acc_ft = float("nan")
        used_perm = None
        if a.label_frac > 0:
            Xtr_d, ytr_d = w["train"]["x"], w["train"]["regime"]
            n_lab = max(1, int(a.label_frac * len(Xtr_d)))
            rng = np.random.default_rng(seed + 777)
            sel = rng.choice(len(Xtr_d), size=n_lab, replace=False)
            xl = torch.from_numpy(Xtr_d[sel]).to(dev)
            yl = torch.from_numpy(ytr_d[sel]).long().to(dev)      # [n, C]

            # 原型是无序的：先用标定集解出"哪个原型对应哪个机制"，再上 CE。
            # 不做这一步直接 CE，等价于给路由器一个乱编号的标签，会把它训坏。
            with torch.no_grad():
                zl, _ = router(xl)
                best, best_p = -1.0, tuple(range(router.K))
                for p in permutations(range(router.K)):
                    pp = torch.tensor(p)
                    accp = (zl[:, :, pp].argmax(-1) == yl).float().mean().item()
                    if accp > best:
                        best, best_p = accp, p
                used_perm = list(best_p)
            ft = torch.optim.Adam(router.parameters(), lr=a.ft_lr)
            for _ in range(a.ft_steps):
                router.train()
                _, l_ss = router(xl)
                zl, _ = router(xl)
                pp = torch.tensor(used_perm, device=zl.device)
                ce = F.cross_entropy(zl[:, :, pp].reshape(-1, router.K), yl.reshape(-1))
                loss = ce + 0.5 * l_ss          # 保留自监督项，防止原型漂走
                ft.zero_grad(set_to_none=True)
                loss.backward()
                ft.step()
            acc_ft, usage, _ = evaluate(router, Xte, yte, dev)
            print(f"  seed={seed} 半监督微调（{a.label_frac:.0%} = {n_lab} 窗）: "
                  f"gate_acc {acc_ss:.3f} -> {acc_ft:.3f}  perm={used_perm}", flush=True)

        rec = dict(alpha=a.alpha, seed=seed, tail=a.tail, steps=a.steps,
                   scales=list(scales),
                   label_frac=a.label_frac, gate_acc=acc,
                   gate_acc_ss=acc_ss, gate_acc_ft=acc_ft,
                   usage=np.asarray(usage).tolist())
        print(f"最终 seed={seed} α={a.alpha}: gate_acc={acc:.3f} "
              f"usage={np.round(usage, 3)}", flush=True)
        if a.ckpt:
            ck = a.ckpt.format(seed=seed, alpha=a.alpha, tail=a.tail,
                               frac=a.label_frac, ft=int(a.ft_steps))
            os.makedirs(os.path.dirname(os.path.abspath(ck)), exist_ok=True)
            torch.save({"state_dict": router.state_dict(), "tail": a.tail,
                        "K": router.K, "perm": used_perm}, ck)
            print(f"  ckpt -> {ck}", flush=True)
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
