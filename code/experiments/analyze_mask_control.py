"""N4c/N4d 的统一汇总与出图：掩码的价值到底在哪里。

三件事：
1. **控制矩阵**（表）：每个数据集上，各对照臂相对 `duet` 的配对差（同配置、同种子）。
2. **密度曲线**（图，左）：在掩码值钱的 ETTm1 上，把 CCM 换成密度可控的固定随机
   模式，画"相对 duet 的差"随密度的变化。`duet` 自己的密度用 `mask_p_mean` 标出。
3. **归因误差棒**（图，右）：各臂的均值 ± SEM，横向条形，按数据集分色。

配置漂移是个真陷阱：同一数据集上有 N4a（30 epoch / d256）与官方（100 epoch）两套，
混在一起配对会算出假的"增益"（第一版就报出过 +64%）。所以这里先按配置签名分组，
每个数据集只取 `duet` 种子数最多的那一套（同分取 epoch 大的），再在组内配对。

    python analyze_mask_control.py
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
LOGS = os.path.join(PROJECT, "results", "logs")
TAB = os.path.join(PROJECT, "results", "tables")
FIG = os.path.join(PROJECT, "results", "figures")

# 能干净区分配置的字段。`experts`/`k` 在 2026-12-03 下午才写进日志，早的官方种子
# 记为 None、晚的记为 2/1——若进签名会把同一套配置拆成两组（踩过）。
CONF = ("d_model", "lr", "batch", "epochs", "loss", "lradj", "max_train")
DS_ORDER = ["ETTh1", "ETTh2", "ETTm1", "Weather", "Electricity"]
ARM_LABEL = {
    "free": "`free` 去掉掩码",
    "msoft": "`msoft` 保结构改软权重",
    "sfix": "`sfix` p+5·静态谱先验",
    "sfix_perm": "`sfix_perm` 标签置换安慰剂",
    "plrd8": "`plrd8` 可学习低秩加性",
    "frozen": "冻结掩码参数（本文件新算）",
}


def sig(r):
    return tuple(r.get(k) for k in CONF)


def signflip(vals) -> float:
    """精确符号翻转检验（双侧）。n ≤ 12 时可枚举。"""
    v = np.asarray(vals, float)
    n = len(v)
    if n > 12 or n < 2:
        return float("nan")
    obs = abs(v.mean())
    hits = 0
    for k in range(1 << n):
        s = np.array([1.0 if (k >> i) & 1 else -1.0 for i in range(n)])
        if abs((v * s).mean()) >= obs - 1e-15:
            hits += 1
    return hits / (1 << n)


def load_all() -> dict:
    rows = {}
    for f in glob.glob(os.path.join(LOGS, "*.jsonl")):
        for line in open(f, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if not isinstance(r, dict) or "dataset" not in r or "seed" not in r:
                continue
            if "mode" not in r or "test_mse" not in r:
                continue
            # 冻结掩码臂在日志里 mode 仍是 duet，用 freeze_mask 字段区分
            arm = "frozen" if r.get("freeze_mask") else r["mode"]
            rows[(r["dataset"], sig(r), r["seed"], arm)] = r
    return rows


def pick_config(rows: dict) -> dict:
    """每个数据集选 duet 种子数最多的配置；同分取 epochs 大者。"""
    cnt = {}
    for (ds, s, seed, arm) in rows:
        if arm == "duet":
            cnt[(ds, s)] = cnt.get((ds, s), 0) + 1
    pick = {}
    for (ds, s), c in cnt.items():
        rank = (c, s[CONF.index("epochs")] or 0)
        if ds not in pick or rank > pick[ds][1]:
            pick[ds] = (s, rank)
    return {ds: v[0] for ds, v in pick.items()}


def table(rows: dict, pick: dict) -> tuple[list, dict]:
    out, meta = [], {}
    for ds in DS_ORDER:
        if ds not in pick:
            continue
        s = pick[ds]
        base = {seed: r["test_mse"] for (d, sg, seed, arm), r in rows.items()
                if d == ds and sg == s and arm == "duet"}
        if not base:
            continue
        meta[ds] = {"n_duet": len(base), "duet": float(np.mean(list(base.values()))),
                    "duet_sd": float(np.std(list(base.values()), ddof=1)) if len(base) > 1 else 0.0,
                    "epochs": s[CONF.index("epochs")], "d_model": s[0]}
        arms = {}
        for (d, sg, seed, arm), r in rows.items():
            if d != ds or sg != s or arm == "duet" or seed not in base:
                continue
            arms.setdefault(arm, []).append((seed, (r["test_mse"] - base[seed]) / base[seed] * 100,
                                             r.get("mask_p_mean")))
        for arm, v in arms.items():
            v.sort()
            dev = np.array([x[1] for x in v])
            dens = [x[2] for x in v if x[2] is not None]
            out.append(dict(dataset=ds, arm=arm, n=len(dev), mean=float(dev.mean()),
                            sem=float(dev.std(ddof=1) / np.sqrt(len(dev))) if len(dev) > 1 else 0.0,
                            pos=int((dev > 0).sum()), p=signflip(dev),
                            density=float(np.mean(dens)) if dens else None))
    return out, meta


def fig_density(rows: dict, pick: dict, fp: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ds = "ETTm1"
    s = pick.get(ds)
    if s is None:
        return
    base = {seed: r["test_mse"] for (d, sg, seed, arm), r in rows.items()
            if d == ds and sg == s and arm == "duet"}
    pts = []
    for (d, sg, seed, arm), r in rows.items():
        if d != ds or sg != s or seed not in base or not arm.startswith("rsp"):
            continue
        if arm.endswith("s"):
            continue                      # 逐样本重采样版单独看，不进密度曲线
        import re
        m_den = re.match(r"rsp(\d+)$", arm)
        if not m_den:
            continue
        den = int(m_den.group(1)) / 100
        pts.append((den, (r["test_mse"] - base[seed]) / base[seed] * 100))
    free = [(1.0, (r["test_mse"] - base[seed]) / base[seed] * 100)
            for (d, sg, seed, arm), r in rows.items()
            if d == ds and sg == s and arm == "free" and seed in base]
    pts += free
    dens = [r for (d, sg, seed, arm), r in rows.items()
            if d == ds and sg == s and arm == "duet" and r.get("mask_p_mean")]
    own = float(np.mean([r["mask_p_mean"] for r in dens])) if dens else 0.35

    xs = sorted({p[0] for p in pts})
    mx, my, me = [], [], []
    for x in xs:
        v = np.array([p[1] for p in pts if p[0] == x])
        mx.append(x)
        my.append(v.mean())
        me.append(v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0)

    plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9.0, "axes.labelsize": 8.5,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 170, "savefig.dpi": 170, "savefig.bbox": "tight",
                         "legend.frameon": False,
                         # 中文标签必须有 CJK 字体，DejaVu 会把这些字画成方块
                         "font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                         "axes.unicode_minus": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0),
                             gridspec_kw={"width_ratios": [1.0, 1.45], "wspace": 0.62})
    ax = axes[0]
    ax.errorbar(mx, my, yerr=me, marker="o", ms=4, lw=1.2, capsize=2.5,
                color="#2b6cb0", label="固定随机掩码（密度可控）")
    ax.axhline(0, color="#4a5568", lw=1.0)
    ax.axvline(own, color="#c53030", lw=1.0, ls="--")
    ax.plot([own], [0], marker="s", ms=6, color="#c53030",
            label=f"duet 自身（密度 {own:.3f}）")
    ax.set_xlabel("掩码密度（保留的通道对数比例）")
    ax.set_ylabel("相对 duet 的 MSE 变化 (%)")
    ax.set_title("ETTm1：掩码的价值几乎全在密度")
    ax.set_xlim(-0.04, 1.08)
    ax.legend(loc="upper center", bbox_to_anchor=(0.58, 1.0), fontsize=7.0)

    ax = axes[1]
    colors = {"ETTh1": "#2b6cb0", "ETTh2": "#2f855a", "ETTm1": "#b7791f",
              "Weather": "#805ad5", "Electricity": "#718096"}
    arms_tab, _ = table(rows, pick)
    y0 = 0
    yt, yl = [], []
    for ds in DS_ORDER:
        sel = [t for t in arms_tab if t["dataset"] == ds]
        if not sel:
            continue
        for t in sel:
            lab = t["arm"]
            ax.barh(y0, t["mean"], xerr=t["sem"], height=0.72,
                    color=colors.get(ds, "#4a5568"), alpha=0.85,
                    error_kw=dict(lw=0.8, capsize=2))
            yt.append(y0)
            yl.append(f"{ds} · {lab}")
            y0 -= 1
        y0 -= 0.6
    ax.axvline(0, color="#4a5568", lw=1.0)
    ax.set_yticks(yt)
    ax.set_yticklabels(yl, fontsize=6.2)
    ax.invert_yaxis()
    ax.set_xlabel("相对 duet 的 MSE 变化 (%)，负 = 更好")
    ax.set_title("各对照臂（误差棒 = SEM）")
    fig.savefig(fp, bbox_inches="tight")
    print("图 →", fp)


def main() -> None:
    rows = load_all()
    pick = pick_config(rows)
    tab, meta = table(rows, pick)

    lines = ["# 掩码控制矩阵（官方配置、同种子配对）", ""]
    for ds, m in meta.items():
        lines.append(f"- **{ds}**：`duet` = {m['duet']:.4f} ± {m['duet_sd']:.4f}"
                     f"（{m['n_duet']} 种子，d_model={m['d_model']}, {m['epochs']} epochs）")
    lines += ["", "| 数据集 | 臂 | n | 相对 duet (%) | SEM | 正号 | p | 掩码密度 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for t in sorted(tab, key=lambda x: (DS_ORDER.index(x["dataset"]), x["mean"])):
        dens_str = "—" if t["density"] is None else f"{t['density']:.4f}"
        lines.append(f"| {t['dataset']} | `{t['arm']}` | {t['n']} | **{t['mean']:+.3f}** | "
                     f"{t['sem']:.3f} | {t['pos']}/{t['n']} | {t['p']:.3f} | {dens_str} |")
    os.makedirs(TAB, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    open(os.path.join(TAB, "mask_control_summary.md"), "w", encoding="utf-8").write(
        "\n".join(lines) + "\n")
    open(os.path.join(TAB, "mask_control_summary.json"), "w", encoding="utf-8").write(
        json.dumps(dict(meta=meta, rows=tab), indent=2, ensure_ascii=False))
    print("\n".join(lines))
    fig_density(rows, pick, os.path.join(FIG, "fig_mask_control.png"))


if __name__ == "__main__":
    main()
