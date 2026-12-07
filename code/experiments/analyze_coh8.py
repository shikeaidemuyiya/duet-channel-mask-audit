"""第 8 轮：相干掩码对照重算（Weather 口径修复 + ETTm1 同批补齐）。

与 `analyze_coh.py` 的三处不同：

1. **基线取同批 duet**。旧表从 `official_sfix_*` 借 duet（Weather 0.1513），
   与本批不同会话，配对差的分母本身是另一个口径。这里只认同一份 jsonl 里的 duet。
2. **先打印配置指纹**。本批存在的唯一理由是 `fc_dropout` 0.1→0.2 这一个修复，
   所以表之前必须能一眼看出：全批 fc_dropout 是否真的都是 0.2、loss 是否都是 mae、
   patience 是否都是 8。字段缺失的旧日志在这一步就会露出来。
3. **报 MDE**。三种子的 MDE 通常在 1% 量级，比被比较的效应还大；
   不写出来，"−0.46%"这种数会被当成结论。

    python -m experiments.analyze_coh8
"""
from __future__ import annotations

import collections
import json
import os
import sys

import numpy as np

from experiments.analyze_r7 import mde, sign_p

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
LOGS = os.path.join(ROOT, "results", "logs")
TAB = os.path.join(ROOT, "results", "tables")

FILES = ["r8_coh_Weather", "r8_coh_ETTm1"]
# 口径指纹：任一项在本批内不一致，表就没有可比性
FP = ("loss", "fc_dropout", "dropout", "patience", "epochs", "d_model", "d_ff",
      "e_layers", "experts", "k", "batch", "lr")


def load(name: str) -> list[dict]:
    p = os.path.join(LOGS, f"{name}.jsonl")
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def rspd_anchor(ds: str, seeds: set[int]) -> dict[int, float]:
    """同边数随机锚：取 r7 的 `rspd`（duet 实际度序列、精确同边数、图冻结）。

    为什么不用本批的 `rsp20`：`RandomPatternMask` 是单次 ER 抽样，C 小的时候
    实际密度会漂——Weather 三个种子实测 0.211/0.288/…，名义 0.20 只是名义值。
    而 `rspd` 的边数由 `spectral_binary_pattern(..., n_edge)` 钉死在 duet 的
    实际边数上，是"同稀疏度、随机换边"的严格版本。
    它的 duet 基线与本批逐种子同值（Weather s1 = 0.15346 两批一致），
    所以可以直接借用而不会引入第二套口径。
    """
    rows = load(f"r7_{ds}")
    base = {r["seed"]: r["test_mse"] for r in rows if r["mode"] == "duet"}
    arm = {r["seed"]: r["test_mse"] for r in rows if r["mode"] == "rspd"}
    return {s: arm[s] for s in (set(base) & set(arm) & seeds)}, base


def fingerprint(rows: list[dict]) -> tuple[dict, list[str]]:
    """返回（字段→取值集合, 不一致字段列表）。缺字段记为 None 并单独标出。"""
    out: dict[str, set] = {}
    for k in FP:
        out[k] = {r.get(k) for r in rows}
    bad = [k for k, v in out.items() if len(v) > 1]
    miss = [k for k, v in out.items() if v == {None}]
    return out, bad + [f"{k}(缺失)" for k in miss]


def main() -> int:
    L = ["# 相干掩码对照 · 第 8 轮（同批 duet 基线，Weather fc_dropout 修复）\n",
         "配对量 `(臂 − duet)/duet×100`，**正 = duet 更好（臂更差）**。"
         "duet 取**同一份日志**内的同种子 run，不再借历史基线。\n"]

    # ---------- 1. 口径指纹 ----------
    L += ["## 1. 本批口径指纹\n",
          "只修一个变量（Weather `fc_dropout` 0.1→0.2）；其余与 r7 全库一致，"
          "否则差值归因不到掩码上。\n",
          "| 数据集 | run 数 | " + " | ".join(FP) + " | 不一致 |",
          "|---|---:|" + "---:|" * len(FP) + "---|"]
    ok_all = True
    for name in FILES:
        rows = load(name)
        if not rows:
            L.append(f"| {name} | 0 | （无数据）|")
            continue
        fp, bad = fingerprint(rows)
        ok_all &= not bad
        cells = []
        for k in FP:
            v = fp[k]
            cells.append("—" if v == {None} else "/".join(sorted(str(x) for x in v)))
        L.append(f"| {name[7:]} | {len(rows)} | " + " | ".join(cells) + " | "
                 + ("**" + ", ".join(bad) + "**" if bad else "无") + " |")
    L.append("")

    # ---------- 2. 主表 ----------
    L += ["## 2. 配对对照\n",
          "`配对差` 与 `MDE` 都是相对本批 duet 的同种子配对；"
          "`臂−随机` = 该臂的配对差减去**同边数随机**（`rspd`）的配对差，"
          "正 = 臂比随机还差。\n",
          "| 数据集 | 臂 | 密度 p̄ | mse | 配对差 % | sd | 正号 | 符号 p | MDE(80%) | 臂−随机 |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    detail: dict[str, dict] = {}
    for name in FILES:
        rows = load(name)
        if not rows:
            continue
        ds = name[7:]
        base = {r["seed"]: r["test_mse"] for r in rows if r["mode"] == "duet"}
        if not base:
            L.append(f"| {ds} | — | | | | | | | | （本批缺 duet）|")
            continue
        agg = collections.defaultdict(list)
        for r in rows:
            if r["mode"] != "duet" and r["seed"] in base:
                agg[r["mode"]].append(r)
        # 同边数随机锚（r7 的 rspd）：逐种子配对差
        anch, _ = rspd_anchor(ds, set(base))
        g_anchor = {s: (anch[s] - base[s]) / base[s] * 100 for s in anch}
        dmean = float(np.mean(list(base.values())))
        detail[ds] = {"duet": dmean, "n": len(base), "rspd_n": len(anch),
                      "rspd_g": float(np.mean(list(g_anchor.values()))) if g_anchor else float("nan")}
        for mode in sorted(agg):
            rs = agg[mode]
            g = np.array([(r["test_mse"] - base[r["seed"]]) / base[r["seed"]] * 100 for r in rs])
            dens = float(np.mean([r.get("mask_density", np.nan) for r in rs]))
            pos = int((g > 0).sum())
            net = "—"
            common = [r["seed"] for r in rs if r["seed"] in g_anchor]
            if common and g_anchor:
                gg = np.array([(r["test_mse"] - base[r["seed"]]) / base[r["seed"]] * 100
                               for r in rs if r["seed"] in g_anchor])
                ga = np.array([g_anchor[s] for s in common])
                net = f"{gg.mean() - ga.mean():+.2f}"
            L.append(f"| {ds} | `{mode}` | {dens:.3f} | "
                     f"{np.mean([r['test_mse'] for r in rs]):.4f} | "
                     f"**{g.mean():+.2f}** | {g.std(ddof=1):.2f} | "
                     f"{pos}/{len(g)} | {sign_p(pos, len(g)):.3f} | "
                     f"{mde(g):.2f} | {net} |")
        L.append(f"| {ds} | `duet`（基线） | — | {dmean:.4f} | — | — | — | — | — | — |")
    L.append("")
    for ds, d in detail.items():
        if d["rspd_g"] == d["rspd_g"]:
            L.append(f"- {ds}：同边数随机 `rspd`（{d['rspd_n']} 种子）本身 "
                     f"{d['rspd_g']:+.2f}% —— 这是「随机换边」的起点，"
                     f"不以它为参照就会把「任何稀疏化都带一点」错记成掩码的功劳。")
    L.append("")

    # ---------- 3. 与旧表的对照 ----------
    L += ["## 3. 与旧表（fc_dropout 混用那版）的逐格对照\n",
          "旧表 Weather 全批 `fc_dropout=0.1`、基线借自 `official_sfix_Weather`（0.1513）。"
          "下表只回答一件事：修掉 dropout 之后，哪些符号翻了。\n",
          "| 数据集 | 臂 | 旧配对差 % | 新配对差 % | 翻转 |",
          "|---|---|---:|---:|---|"]
    old = {}
    op = os.path.join(TAB, "coh_mask.md")
    if os.path.exists(op):
        for line in open(op, encoding="utf-8"):
            c = [x.strip() for x in line.strip().strip("|").split("|")]
            if len(c) == 8 and c[1].startswith("`") and "基线" not in c[1]:
                try:
                    old[(c[0], c[1].strip("`"))] = float(c[4].strip("*"))
                except ValueError:
                    pass
    for name in FILES:
        rows = load(name)
        if not rows:
            continue
        ds = name[7:]
        base = {r["seed"]: r["test_mse"] for r in rows if r["mode"] == "duet"}
        for mode in sorted({r["mode"] for r in rows} - {"duet"}):
            rs = [r for r in rows if r["mode"] == mode and r["seed"] in base]
            if not rs:
                continue
            g = np.array([(r["test_mse"] - base[r["seed"]]) / base[r["seed"]] * 100 for r in rs])
            o = old.get((ds, mode))
            flip = "—"
            if o is not None and abs(o) > 1e-9 and abs(g.mean()) > 1e-9:
                flip = "**是**" if np.sign(o) != np.sign(g.mean()) else "否"
            L.append(f"| {ds} | `{mode}` | " + (f"{o:+.2f}" if o is not None else "—")
                     + f" | {g.mean():+.2f} | {flip} |")
    L.append("")

    # ---------- 4. 复现性：同配置重跑 vs 换窗口集 vs 换 dropout ----------
    L += ["## 4. 新旧逐 run 对照：差异到底由什么引起\n",
          "这一节只做归因，不做结论。两类差异必须分开看：\n",
          "- **ETTm1**：新旧批 `fc_dropout` 都是 0.2，`coh`/`plv`（以及 `rsp`）**逐位相同**，"
          "说明训练链路是确定性的。只有 `cohd`/`plvd` 变了——它们要先把相干度阈值校到靶 `p̄`，"
          "而靶由**训练窗口集**上的蒙特卡洛均值给出（旧批 0.355，本批全量 33953 窗 0.357）。"
          "靶一动，阈值一动，整张子图换掉，结果差 ±1.2%。同一条命令重跑"
          "（`r8_repro_ETTm1.jsonl`）得到 `0.29430 → 0.29430`，差 0.00%，所以这不是随机性。\n",
          "- **Weather**：新旧批 `fc_dropout` 不同（0.1→0.2），于是**全臂都变了，"
          "包括没有任何结构的 `rsp20`**（s2 上 +3.36%）。这正是旧表不能用的直接证据："
          "一个与掩码设计无关的 dropout 旋钮，能把纯随机图挪动 3 个点——比"
          "「相干掩码 vs duet」要测的 1 点还大。\n",
          "| 数据集 | 臂 | 种子 | 旧 mse | 新 mse | 相对差 % | fc 旧→新 | 靶 p̄ 旧→新 |",
          "|---|---|---:|---:|---:|---:|---|---|"]
    for name in FILES:
        rows = load(name)
        if not rows:
            continue
        ds = name[7:]
        om = {(r["mode"], r["seed"]): r for r in load(f"coh_{ds}")}
        for r in rows:
            k = (r["mode"], r["seed"])
            if k not in om:
                continue
            o = om[k]
            d = (r["test_mse"] - o["test_mse"]) / o["test_mse"] * 100
            same = "（同）" if abs(d) < 1e-6 else ""
            L.append(f"| {ds} | `{r['mode']}` | {r['seed']} | {o['test_mse']:.5f} | "
                     f"{r['test_mse']:.5f} | {d:+.2f}{same} | "
                     f"{o.get('fc_dropout')}→{r.get('fc_dropout')} | "
                     f"{o.get('coh_pbar') or float('nan'):.3f}→"
                     f"{r.get('coh_pbar') or float('nan'):.3f} |")
    L.append("")

    out = os.path.join(TAB, "coh_mask_r8.md")
    os.makedirs(TAB, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n口径指纹{'一致' if ok_all else '**不一致，表仅作参考**'}")
    print(f"落盘 -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
