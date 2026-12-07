"""
真实数据结果分析：配对差 + 精确符号翻转检验

为什么不用 t 检验
----------------
每个数据集只有 3~8 个种子，效应量（0.5~1%）与种子间标准差同量级。
t 检验在这个样本量下依赖正态假设，而配对设计的正确零分布是**符号翻转**：
若"臂与基线没有差别"，则每个种子的差值符号可以任意翻转而不改变分布。
枚举 2^n 种翻转即得精确 p 值（n≤12 时 4096 种，瞬间算完），无需 scipy。

报告口径
--------
- `vs duet`：静态先验相对逐窗掩码（R3b 的主论断）
- `vs free`：相对"完全不过滤"（掩码这件事本身值不值）
两者要一起看：只赢 duet 但输给 free，说明"静态比逐窗好，但掩码仍然有害"，
这跟"静态先验是有用的先验"是两句不同的话。
"""

from __future__ import annotations

import glob
import itertools
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
LOGS = os.path.join(PROJECT, "results", "logs")
TABLES = os.path.join(PROJECT, "results", "tables")

ARMS = ["duet", "free", "sfix", "plrd8", "plr8", "msoft"]


def ordered_arms(rows: list[dict]) -> list[str]:
    """先把固定臂按固定顺序排，再把其余臂（bl00/bl25/… 这类消融）按名字追加在后面。"""
    have = {r["mode"] for r in rows}
    out = [a for a in ARMS if a in have]
    out += sorted(have - set(out))
    return out


def load_rows() -> dict[str, list[dict]]:
    """按数据集合并多个日志文件。

    `real_ETTh1_s46.jsonl`（补种子）与 `real_ETTh1_lambda.jsonl`（λ 消融）
    其实是同一个数据集的延续，各文件的臂互不重叠、种子互补，所以按数据集名前缀
    合并；否则 λ 表里没有 `duet` 就没法算配对差。
    """
    out = {}
    for p in sorted(glob.glob(os.path.join(LOGS, "real_*.jsonl"))):
        raw = os.path.basename(p)[5:-6]
        if raw.startswith("smoke"):
            continue
        name = raw.split("_")[0]
        rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        if rows:
            out.setdefault(name, []).extend(rows)
    return out


def paired(rows: list[dict], arm: str, base: str) -> tuple[np.ndarray, list[int]]:
    """同种子配对取相对差（%）。返回 (差数组, 用到的种子)。"""
    b = {r["seed"]: r["test_mse"] for r in rows if r["mode"] == base}
    a = {r["seed"]: r["test_mse"] for r in rows if r["mode"] == arm}
    seeds = sorted(set(a) & set(b))
    d = np.array([(a[s] - b[s]) / b[s] * 100 for s in seeds])
    return d, seeds


def signflip_p(d: np.ndarray) -> float:
    """精确（枚举）双侧符号翻转检验。n>12 时退化为 4000 次随机翻转。"""
    n = len(d)
    if n == 0:
        return float("nan")
    obs = abs(d.mean())
    if n <= 12:
        cnt = 0
        for signs in itertools.product((1, -1), repeat=n):
            if abs((d * np.array(signs)).mean()) >= obs - 1e-12:
                cnt += 1
        return cnt / 2 ** n
    rng = np.random.default_rng(0)
    cnt = sum(abs((d * rng.choice([-1, 1], n)).mean()) >= obs - 1e-12 for _ in range(4000))
    return (cnt + 1) / 4001


def fmt(d: np.ndarray) -> str:
    """表格单元：`均值 ± 标准差（同号数/n，p=…）`。不用竖线，免得撑破 Markdown 表格。"""
    if len(d) == 0:
        return "—"
    sd = d.std(ddof=1) if len(d) > 1 else float("nan")
    p = signflip_p(d)
    pos = int((d > 0).sum())
    return f"{d.mean():+.2f} ± {sd:.2f}（{pos}/{len(d)}，p={p:.3f}）"


def main() -> int:
    data = load_rows()
    if not data:
        print("没有 real_*.jsonl")
        return 1
    lines = ["# 真实数据（N4a）结果汇总", "",
             "差值单位：相对基线 MSE 的百分比，**负号 = 更好**。",
             "单元格为 `均值 ± 标准差（同号数/种子数，p）`；p 为精确符号翻转检验（双侧）。", ""]
    for name in sorted(data):
        rows = data[name]
        arms = ordered_arms(rows)
        seeds = sorted({r["seed"] for r in rows})
        m0 = rows[0]
        lines += [f"## {name}", "",
                  f"C={m0['channels']}，L={m0['seq_len']}，H={m0['pred_len']}，"
                  f"种子 {seeds}，max_train={m0['max_train']}，epochs={m0['epochs']}，"
                  f"d_model={m0['d_model']}，loss={m0['loss']}", "",
                  "| 臂 | 绝对 MSE | 相对 duet | 相对 free | 密度 | 掩码参数 |",
                  "|---|---:|---|---|---:|---:|"]
        for a in arms:
            sub = [r for r in rows if r["mode"] == a]
            mse = np.mean([r["test_mse"] for r in sub])
            d_duet, _ = paired(rows, a, "duet")
            d_free, _ = paired(rows, a, "free")
            dens = np.mean([r["mask_density"] for r in sub])
            mp = sub[0]["mask_params"]
            lines.append(f"| `{a}` | {mse:.4f} | {fmt(d_duet)} | "
                         f"{'—' if a == 'free' else fmt(d_free)} | {dens:.3f} | {mp} |")
        lines.append("")

        # 三个判决问题，逐条给答案
        q = []
        for arm, base, label in (("sfix", "duet", "sfix 赢 duet？(R3b 硬门槛)"),
                                 ("plrd8", "duet", "plrd8 赢 duet？"),
                                 ("sfix", "free", "sfix 赢 free？(掩码值不值)"),
                                 ("plrd8", "free", "plrd8 赢 free？")):
            if not (any(r["mode"] == arm for r in rows) and any(r["mode"] == base for r in rows)):
                continue
            d, s = paired(rows, arm, base)
            q.append(f"- **{label}** {fmt(d)}，差值 {np.round(d, 2).tolist()}")
        lines += q + [""]
    os.makedirs(TABLES, exist_ok=True)
    out = os.path.join(TABLES, "real_n4a_summary.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print(f"\n写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
