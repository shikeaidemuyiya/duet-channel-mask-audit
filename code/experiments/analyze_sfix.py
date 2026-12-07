"""sfix 跨数据集判决：配对相对差、符号翻转 p、以及"降均值 vs 降方差"的分解。

为什么要单独一个脚本
--------------------
`sfix` 在 ETTh1 上是 6/6 全负（p=0.031），但在 ETTh2/ETTm1/ETTm2 上初看是"均值打平、
方差变小"。这两种结果都可以被写成"有效"，但只有前者是**改进**，后者最多是**正则化**。
所以本脚本把两件事分开报：

  mean_shift = 配对差（sfix − duet）的均值        —— 有没有变准
  var_ratio  = sd(sfix)/sd(duet)                   —— 有没有变稳

配对差的 sd 与 duet 自身的 sd 不是一回事：duet 的种子漂移可能是共模的（某些种子
整体更难），配对差把它消掉。两者都报，读者才能自己判断。
"""
import json
import glob
import os
from itertools import product

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOGS = os.path.join(HERE, "results", "logs")


def signflip_p(v):
    """精确符号翻转检验（双侧，H0：符号随机）。n 大时退化为正态近似。"""
    v = np.asarray(v, dtype=float)
    n = len(v)
    if n <= 16:
        obs = abs(v.mean())
        hit = 0
        for sg in product([1, -1], repeat=n):
            if abs((v * np.array(sg)).mean()) >= obs - 1e-15:
                hit += 1
        return hit / (2 ** n)
    # n>16 时 2^n 太多，用 √n·mean/sd 的 t 近似（双侧）
    from math import erf, sqrt
    t = abs(v.mean()) / (v.std(ddof=1) / sqrt(n))
    # 正态近似（n≥17 时足够）
    return 2 * (1 - 0.5 * (1 + erf(t / sqrt(2))))


# 注意：`experts` / `k` 不进签名。它们在 2026-12-03 下午才加入日志，早期官方配置
# 的种子 1–3 记为 None、4–6 记为 2/1，同一套配置被拆成两个签名，于是"6 个种子"
# 被读成"3 + 3"，脚本去选了旧配置。签名只取能干净区分配置的那些字段。
CONF = ("d_model", "lr", "batch", "epochs", "loss", "lradj", "max_train")


def _sig(r):
    """配置签名。不同配置的 duet 绝对值差 7% 以上，混在一起做配对是错的
    （第一版就混进来过 Electricity 的 20-epoch 旧行，报出 +64%）。"""
    return tuple(r.get(k) for k in CONF)


def collect(arm="sfix", dataset=None):
    """先按配置签名分组，再在每个数据集里选"duet 种子最多"的那一套配置。"""
    pool = {}
    for f in glob.glob(os.path.join(LOGS, "*.jsonl")):
        for line in open(f, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if "dataset" not in r or "seed" not in r:
                continue
            if r["mode"] not in ("duet", arm):
                continue
            if dataset and r["dataset"] != dataset:
                continue
            pool[(r["dataset"], _sig(r), r["seed"], r["mode"])] = r
    # 每个数据集选配置
    cnt = {}
    for (ds, sig, seed, m) in pool:
        if m == "duet":
            cnt[(ds, sig)] = cnt.get((ds, sig), 0) + 1
    pick = {}
    for (ds, sig), c in cnt.items():
        # 同分时按 (种子数, epochs) 取大——ETTh1 的 N4a 配置(30ep)与官方(100ep)
        # 各有 6 个种子，只按计数会随机选到旧配置。
        rank = (c, sig[CONF.index("epochs")] or 0)
        if ds not in pick or rank > pick[ds][1]:
            pick[ds] = (sig, rank)
    best = {}
    for (ds, sig, seed, m), r in pool.items():
        if ds in pick and pick[ds][0] == sig:
            best[(ds, seed, m)] = r
    return best


def report(arm="sfix"):
    rows = collect(arm)
    datasets = sorted({k[0] for k in rows})
    lines = [f"# `{arm}` 跨数据集判决", "",
             "配对口径：同数据集、同种子、同配置（官方超参），`duet` 为基线。", ""]
    lines += ["| 数据集 | n | `duet` | `%s` | 配对差 | sd(配对差) | 符号翻转 p | sd 比 |" % arm,
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    detail = []
    for ds in datasets:
        cells = {}
        for (d, s, m), r in rows.items():
            if d != ds:
                continue
            cells.setdefault(s, {})[m] = r["test_mse"]
        pair = [(s, c["duet"], c[arm]) for s, c in cells.items()
                if "duet" in c and arm in c]
        if not pair:
            continue
        s_arr = np.array([p[0] for p in pair])
        du = np.array([p[1] for p in pair])
        sf = np.array([p[2] for p in pair])
        rel = (sf - du) / du * 100
        p = signflip_p(rel)
        lines.append(
            f"| {ds} | {len(pair)} | {du.mean():.4f} ± {du.std(ddof=1):.4f} | "
            f"{sf.mean():.4f} ± {sf.std(ddof=1):.4f} | **{rel.mean():+.3f}% ± "
            f"{rel.std(ddof=1):.3f}** | {rel.std(ddof=1):.3f} | {p:.3f} | "
            f"{sf.std(ddof=1)/du.std(ddof=1):.2f} |")
        detail.append((ds, sorted(pair), rel))
    lines += ["", "逐种子配对差（%）：", ""]
    for ds, pair, rel in detail:
        lines.append(f"- **{ds}**：" + "  ".join(f"s{s}:{v:+.2f}" for (s, _, _), v in zip(pair, rel)))
    txt = "\n".join(lines)
    out = os.path.join(HERE, "results", "tables", f"{arm}_cross_dataset.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)
    print(f"\n⟹ {out}")


if __name__ == "__main__":
    import sys
    report(sys.argv[1] if len(sys.argv) > 1 else "sfix")
