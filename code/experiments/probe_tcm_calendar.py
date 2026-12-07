"""TCM（时间侧"聚类"）到底聚的是什么？——第 5 轮评审 §4 的真实数据探针

评审要的是"ETTh1 昼夜 / Electricity 工作日"的吻合度检验，预期"0.5 左右 ⟹
dual 是同一谱算子用两次"。读代码 + 前向核查之后，问题能问得比吻合度更硬：

    `encoder.forward`：`mean = torch.mean(x, dim=-1)` 作用在 (B·C, L, 1) 上，
    **最后一个维度是 1，所以这一步是空操作**（变量名叫 mean，其实是整个窗口）。
    随后 `Linear(L→h) → ReLU → Linear(h→K)`：门控是**窗口的一个线性投影**。

由此可测的三件事
----------------
1. **正齐次（尺度不变）**：ReLU 正齐次 ⟹ 窗口整体乘 c>0 时两个 logit 同乘 c，
   `argmax` 逐位不变。所以它聚的是**形状**，不是幅度/水平。
2. **形状依赖**：把窗内 512 点随机置换（幅度分布不变、形状全毁），
   assignment 应当大幅改变——这才证明它不是"只看均值"。
3. **日历吻合**（评审要的那一项）：与昼夜/工作日标签的均衡准确率、窗级投票、
   以及置换零分布；并报"窗口均值的 AUC"，用于说明吻合度里有多少来自水平。

结论口径：吻合度是描述量，不是机制证据。机制证据是 1 与 2。

用法
----
    python -m experiments.probe_tcm_calendar --dataset ETTh1 --epochs 100
    python -m experiments.probe_tcm_calendar --dataset Electricity --epochs 100 --max-train 4000
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from data.tfb_loader import DATASETS, LoadSpec, load                # noqa: E402
from experiments.probe_a_forward import OFFICIAL, build            # noqa: E402
from experiments.run_l0_diagnosis import train_one                 # noqa: E402

PROJECT = os.path.dirname(os.path.dirname(HERE))
TAB = os.path.join(PROJECT, "results", "tables")
ROOT = os.path.join(PROJECT, "data", "raw")


def read_dates(dataset: str) -> np.ndarray:
    path = os.path.join(ROOT, DATASETS[dataset]["file"])
    with open(path, newline="", encoding="latin1") as f:
        r = csv.reader(f)
        next(r)
        return np.array([row[0] for row in r])


def calendar_label(dataset: str, stamps: np.ndarray) -> tuple[np.ndarray, str]:
    out = np.zeros(len(stamps), dtype=int)
    if dataset.startswith("ETT"):
        for k, s in enumerate(stamps):
            hh = int(s.split(" ")[1].split(":")[0])
            out[k] = 1 if 6 <= hh < 18 else 0
        return out, "day(06-18)"
    import datetime as dt
    for k, s in enumerate(stamps):
        d = dt.datetime.fromisoformat(s.replace("/", "-").strip())
        out[k] = 1 if d.weekday() < 5 else 0
    return out, "weekday"


def auc(score: np.ndarray, label: np.ndarray) -> float:
    pos, neg = score[label == 1], score[label == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    s = np.concatenate([pos, neg])
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), float)
    ranks[order] = np.arange(1, len(s) + 1)
    rp = ranks[: len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def bal_acc(pred: np.ndarray, label: np.ndarray) -> float:
    acc = [float((pred[label == v] == v).mean()) for v in (0, 1) if (label == v).any()]
    return float(np.mean(acc)) if acc else float("nan")


def run(dataset: str, epochs: int, max_train: int, seed: int, n_eval: int,
        verbose: bool) -> dict:
    o = OFFICIAL[dataset]
    win = load(LoadSpec(dataset, seq_len=512, pred_len=96,
                        max_train=(max_train or None), max_eval=n_eval))
    C = win["meta"]["channels"]
    cfg = build(dataset, seed, C=C)
    # 验证批按显存封顶（与 run_real 同式）：C=321 时 B=128 的掩码 einsum 要 ~13.6 GB
    vb = min(128, max(8, int(2e9 / max(C * C * (512 // 2 + 1) * 4, 1))))
    model, val = train_one("duet", cfg, win, epochs, o["batch"], 5e-4, seed, 8,
                           verbose=verbose, use_oracle=False, noise_p=0.0, warmup=0,
                           router_ckpt=None, oracle_key="regime", plr_from=None,
                           loss="mae", val_batch=vb, lradj="type1", freeze_mask=False)
    model.eval()
    dev = next(model.parameters()).device

    idx = win["test"]["idx"]
    X = win["test"]["x"][np.arange(len(idx))]                     # (N, L, C)
    with torch.no_grad():
        xb = torch.from_numpy(np.ascontiguousarray(X)).to(dev)

        def assign_of(z):                                          # z: (N, L, C)
            ci = z.permute(0, 2, 1).reshape(-1, z.shape[1], 1)
            return model.cluster.gate(ci).argmax(1).reshape(z.shape[0], C).cpu().numpy()

        assign = assign_of(xb)
        # 1) 尺度
        scale = {f"x{c}": float((assign_of(xb * c) == assign).mean())
                 for c in (0.5, 2.0, 5.0)}
        # 2) 窗内置换（形状全毁、幅度分布不变）；取前 300 窗
        M = min(300, len(idx))
        g = torch.Generator().manual_seed(0)
        perm = torch.stack([torch.randperm(512, generator=g) for _ in range(M)])
        xs = xb[:M].cpu()[torch.arange(M)[:, None], perm]
        perm_same = float((assign_of(xs.to(dev)) == assign[:M]).mean())
        # 3) 常数窗（只保留均值，形状全丢）
        mu = xb.mean(1, keepdim=True).expand(-1, 512, -1)
        mean_same = float((assign_of(mu) == assign).mean())

    mean_win = X.mean(1)                                          # (N, C)
    dates = read_dates(dataset)[: win["meta"]["rows"]]
    stamp = dates[idx - 1]
    label, lname = calendar_label(dataset, stamp)
    vote = assign.mean(1) > 0.5
    rng = np.random.default_rng(0)
    null = [bal_acc(vote, rng.permutation(label)) for _ in range(200)]
    res = dict(dataset=dataset, channels=C, experts=int(cfg.num_experts),
               k=int(cfg.k), val_mse=float(val), n_eval=int(len(idx)),
               label=lname, label_frac=float(label.mean()),
               scale_same=scale, perm_same=perm_same, mean_same=mean_same,
               assign_frac=float(assign.mean()),
               auc_mean_label=float(auc(mean_win.mean(1), label)),
               auc_mean_assign=float(np.mean([v for v in
                                              (auc(mean_win[:, c], assign[:, c])
                                               for c in range(C)) if np.isfinite(v)])),
               # 剔除 assignment 恒定（单类）的通道——与日历标签的"吻合"无定义
               agree_by_channel=[float(bal_acc(assign[:, c], label))
                                 for c in range(C)
                                 if len(np.unique(assign[:, c])) > 1],
               n_channels_const=int(sum(len(np.unique(assign[:, c])) == 1
                                        for c in range(C))),
               agree_vote=float(bal_acc(vote, label)),
               agree_null_mean=float(np.mean(null)),
               agree_null_sd=float(np.std(null)))
    res["agree_mean"] = float(np.mean(res["agree_by_channel"]))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ETTh1")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-eval", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", default=os.path.join(TAB, "tcm_calendar.json"))
    a = ap.parse_args()

    r = run(a.dataset, a.epochs, a.max_train, a.seed, a.max_eval, a.verbose)
    print(f"{r['dataset']:12} C={r['channels']:3d} M={r['experts']} k={r['k']} "
          f"val={r['val_mse']:.4f}\n"
          f"  尺度不变: " + " ".join(f"{k}={v:.4f}" for k, v in r["scale_same"].items())
          + f" | 窗内置换 {r['perm_same']:.4f} | 常数窗 {r['mean_same']:.4f}\n"
          f"  日历({r['label']}, 占比 {r['label_frac']:.2f}): 均值 AUC "
          f"{r['auc_mean_label']:.3f} | 均值→assignment AUC {r['auc_mean_assign']:.3f}\n"
          f"  吻合度: 逐通道 {r['agree_mean']:.3f} 窗级投票 {r['agree_vote']:.3f} "
          f"(置换零分布 {r['agree_null_mean']:.3f}±{r['agree_null_sd']:.3f})", flush=True)

    old = []
    if os.path.exists(a.out):
        try:
            old = json.load(open(a.out, encoding="utf-8"))
        except json.JSONDecodeError:
            old = []
    old = [q for q in old if q.get("dataset") != r["dataset"]] + [r]
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(old, f, ensure_ascii=False, indent=1)
    print("saved", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
