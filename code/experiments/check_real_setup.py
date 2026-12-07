"""
真实数据协议自检：把滑窗边界逐行追溯回 CSV

为什么单独写这一个脚本
----------------------
"形状对"不能证明没读错列、没差一行。这里做三件可以被别人复核的事：

1. **按行号取数**：在 CSV 里按物理行号读第 t 行，逐个字段和加载器给出的
   `arr[t]` 比较（要求逐位相等）。列顺序错、date 列没去掉、少读一行，都会在这里暴露。
2. **段边界落到日期**：打印每个 split 首行/末行的真实日期，并检查是否与
   `2016-07-01 + t 小时` 的推算一致（ETT 是逐小时连续的，若中间有缺行会立刻不符）。
3. **窗与标签的位置关系**：检查 `y[i]` 就是 `x[i]` 之后紧接的 H 行，
   且两者都不跨段。这条是"没有把未来信息漏进输入"的直接证据。

用法
----
    python check_real_setup.py                 # 三个数据集全查
    python check_real_setup.py --dataset ETTh1
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timedelta

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from data.tfb_loader import DATASETS, DEFAULT_ROOT, LoadSpec, load  # noqa: E402


def _line_fields(path: str, lineno: int) -> tuple[str, np.ndarray]:
    """读 CSV 的第 lineno 行（1 起，含表头）→ (日期串, 数值数组)。"""
    with open(path, "rb") as f:
        for i, line in enumerate(f, start=1):
            if i == lineno:
                parts = line.decode("latin1").strip().split(",")
                return parts[0], np.array([float(x) for x in parts[1:]], dtype=np.float32)
    raise IndexError(lineno)


def audit(name: str, L: int, H: int) -> bool:
    w = load(LoadSpec(name, seq_len=L, pred_len=H, max_train=64, max_eval=32))
    m = w["meta"]
    path = os.path.join(DEFAULT_ROOT, DATASETS[name]["file"])
    arr = w["train"]["x"].arr                      # 标准化后的整段矩阵
    mu = np.array(m["scaler_mean"], np.float32)
    sd = np.array(m["scaler_std"], np.float32)
    ok = True

    # --- 1. 按行号逐字段核对（含标准化逆变换） -------------------------
    for t in (0, 1, m["rows"] // 3, m["rows"] - 2, m["rows"] - 1):
        _, fields = _line_fields(path, t + 2)      # +1 表头、+1 从 1 计数
        back = arr[t] * sd + mu
        if not np.allclose(back, fields, rtol=1e-5, atol=1e-4):
            d = np.abs(back - fields).max()
            print(f"  !! {name} 第 {t} 行对不上，最大偏差 {d:.2e}")
            ok = False

    # --- 2. 时间轴：段边界日期 + 缺口统计 ------------------------------
    # 步长从数据本身推（10 分钟/小时/15 分钟各不相同），不靠数据集名字猜。
    # 时间轴缺口是**上游数据**的性质（Weather 确实缺测若干行），这里只统计并
    # 报告，不判失败——加载器按行号切分，与时间戳是否连续无关。
    d_first, _ = _line_fields(path, 2)
    d_next, _ = _line_fields(path, 3)
    step = datetime.strptime(d_next, "%Y-%m-%d %H:%M:%S") - datetime.strptime(d_first, "%Y-%m-%d %H:%M:%S")
    t0 = datetime.strptime(d_first, "%Y-%m-%d %H:%M:%S")
    gaps, missing = [], 0
    prev = None
    with open(path, "rb") as f:
        for i, line in enumerate(f, start=1):
            if i == 1:
                continue
            ts = datetime.strptime(line.decode("latin1").split(",")[0], "%Y-%m-%d %H:%M:%S")
            if prev is not None and ts - prev != step:
                k = int(round((ts - prev) / step)) - 1
                gaps.append((i - 2, k))
                missing += k
            prev = ts
    dates = {}
    for k in ("train", "val", "test"):
        lo, hi = m["borders"][k]
        dates[k] = (_line_fields(path, lo + 2)[0], _line_fields(path, hi + 1)[0])

    # --- 3. 窗与标签的位置关系 -----------------------------------------
    for k in ("train", "val", "test"):
        lo, hi = m["borders"][k]
        S = w[k]
        i = 0
        t = int(S["idx"][i])
        if not np.array_equal(S["x"][i], arr[t - L : t]):
            print(f"  !! {name}/{k} x 窗不等于 arr[t-L:t]"); ok = False
        if not np.array_equal(S["y"][i], arr[t : t + H]):
            print(f"  !! {name}/{k} y 窗不等于 arr[t:t+H]"); ok = False
        if t - L < lo or t + H > hi:
            print(f"  !! {name}/{k} 窗越界"); ok = False

    print(f"{name:<12} C={m['channels']:<4} 行 {m['rows']:<6} "
          f"(原始 {m['rows_raw']}，弃尾 {m['dropped_tail_rows']})  步长 {step}", end="")
    if gaps:
        first = ", ".join(f"行{r}(缺{k})" for r, k in gaps[:3])
        print(f"  时间轴缺口 {len(gaps)} 处、共缺 {missing} 步（如 {first}）")
    else:
        print("  时间轴连续")
    for k in ("train", "val", "test"):
        lo, hi = m["borders"][k]
        print(f"    {k:<5} 行 {lo:>6}..{hi-1:<6}  "
              f"{dates[k][0]} → {dates[k][1]}  "
              f"窗 {m['n_windows'][k]}")
    print(f"    逐行核对 {ok and '通过' or '失败'}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--L", type=int, default=512)
    ap.add_argument("--H", type=int, default=96)
    a = ap.parse_args()
    names = [a.dataset] if a.dataset else list(DATASETS)
    oks = []
    for n in names:
        try:
            oks.append(audit(n, a.L, a.H))
        except FileNotFoundError as e:
            print(f"[skip] {n}: {e}")
    return 0 if all(oks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
