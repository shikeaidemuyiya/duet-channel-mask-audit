"""在 `p` 上做"控制谱之后的偏相关"，本身就是个没有自由度的问题

第 5 轮评审 §2.3 要求把分箱偏相关换成半参数加性模型并校准估计器。执行之后
得到的结论比"换成更好的估计器"更彻底：

    **`log p_ij = log 0.99 + log d_min,i − log d_ij` 是定义式，逐位成立。**
    `p` 是（`d_ij`, `d_min,i`）的确定性函数；在它上面做"控制谱之后的偏相关"，
    残差只剩浮点噪声，任何非零的偏相关都只能来自**控制函数设错**。

本脚本给出四层证据

1. **定义式残差**（`struct_residual`）：`log p − (log d_min,i − log d_ij)` 的 sd。
   float32 下应为 1e-7 量级。这一层不需要拟合、没有自由度。
2. **估计器阶梯**（`fit`，四种规格同一份数据）：`binned`（旧）→ `spline`
   （评审要求）→ `spline_ch`（加逐通道效应 `u_i+u_j`）→ `struct`（按定义式）。
   看 `g_range` 怎么随"控制变量越设越对"而掉到 0。
3. **校准**：把 `p` 乘上 `exp(β·|corr|)` 植入已知耦合，看每个估计器的
   `g_range` 随 β 的斜率（功效）与 β=0 时的截距（偏倚）。**偏倚 ≥ 真实数据的
   `g_range` 时，真实数据的非零值不能当证据。**
4. 置换零分布与窗 bootstrap，给阶梯上的每个数配一个不确定性。

用法
----
    python -m experiments.probe_partial_semiparam --datasets ETTh1 Weather --windows 200
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from data.tfb_loader import LoadSpec, load                      # noqa: E402
from experiments.probe_graph_vs_spectrum import p_matrix, binned_partial  # noqa: E402

PROJECT = os.path.dirname(os.path.dirname(HERE))
TAB = os.path.join(PROJECT, "results", "tables")


# ---------------------------------------------------------------- 基
def _mm(x: np.ndarray) -> tuple[np.ndarray, float, float]:
    lo, hi = np.quantile(x, 0.01), np.quantile(x, 0.99)
    if hi - lo < 1e-12:
        hi = lo + 1.0
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0), lo, hi


def basis(x01: np.ndarray, n_knot: int = 3) -> np.ndarray:
    cols = [np.ones_like(x01), x01]
    for k in np.linspace(1, n_knot, n_knot) / (n_knot + 1):
        cols.append(np.clip(x01 - k, 0, None) ** 3)
    return np.column_stack(cols)


def _pen(p: int) -> np.ndarray:
    D = np.zeros((max(p - 2, 0), p))
    for i in range(p - 2):
        D[i, i:i + 3] = [1.0, -2.0, 1.0]
    return D.T @ D if D.size else np.zeros((p, p))


def _solve(B, y, lam, pen):
    return np.linalg.solve(B.T @ B + lam * pen + 1e-9 * np.eye(B.shape[1]), B.T @ y)


# ---------------------------------------------------------------- 加性拟合
def fit(y, d, c, i, j, C, model: str, lam: float = 1e-1,
        iters: int = 60, tol: float = 1e-10, dm=None) -> dict:
    """backfitting：y ≈ u_i + u_j + f(d) + g(c)；`model` 控制哪些块参与。

    model:
      "spline"       : f(d) + g(c)
      "spline_ch"    : u_i + u_j + f(d) + g(c)
      "struct"       : u_i + b·log d + g(c)        （按 log p 的定义式，缺逐窗 d_min）
      "struct_exact" : [1, 2·log d_min,i(逐窗), −2·log d] + g(c)
                       ——定义式的全部回归元都在场，R² 应 ≈1、g_range ≈0。
                       `dm` 为逐观测的 log d_min,i（未取对数前是 d_min）。
    """
    use_u = model in ("spline_ch", "struct")
    d01, dlo, dhi = _mm(d)
    c01, clo, chi = _mm(c)
    if model == "struct":
        Bd = np.column_stack([np.ones_like(d), np.log(np.maximum(d, 1e-12))])
    elif model == "struct_exact":
        Bd = np.column_stack([np.ones_like(d),
                              2.0 * np.log(np.maximum(dm, 1e-30)),
                              np.log(np.maximum(d, 1e-12))])
        lam = 1e-8                                          # 定义式不该被罚
    else:
        Bd = basis(d01)
    Bc = basis(c01)
    pd = np.zeros((Bd.shape[1],) * 2) if model == "struct_exact" else _pen(Bd.shape[1])
    pc = _pen(Bc.shape[1])
    ad = np.zeros(Bd.shape[1])
    ac = np.zeros(Bc.shape[1])
    u = np.zeros(C)
    f = Bd @ ad
    g = Bc @ ac
    uu = (u[i] + u[j]) if use_u else 0.0
    for _ in range(iters):
        ad_n = _solve(Bd, y - g - uu, lam, pd)
        f = Bd @ ad_n
        if use_u:
            r = y - f - g
            u_n = np.zeros(C)
            cnt = np.zeros(C)
            np.add.at(u_n, i, r)
            np.add.at(cnt, i, 1)
            np.add.at(u_n, j, r)
            np.add.at(cnt, j, 1)
            u_n = np.where(cnt > 0, u_n / np.maximum(cnt, 1), 0.0)
            u = u_n - u_n.mean()
            uu = u[i] + u[j]
        ac_n = _solve(Bc, y - f - uu, lam, pc)
        g = Bc @ ac_n
        if max(np.abs(ad_n - ad).max(), np.abs(ac_n - ac).max()) < tol:
            ad, ac = ad_n, ac_n
            break
        ad, ac = ad_n, ac_n
    g = g - g.mean()
    grid = np.linspace(np.quantile(c, 0.05), np.quantile(c, 0.95), 40)
    g01 = np.clip((grid - clo) / max(chi - clo, 1e-12), 0.0, 1.0)
    g_grid = basis(g01) @ ac
    g_grid -= g_grid.mean()
    fitted = f + g + ((u[i] + u[j]) if use_u else 0.0)
    ss_res = float(((y - fitted) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return dict(g_range=float(g_grid.max() - g_grid.min()),
                g_grid=g_grid.tolist(), grid=grid.tolist(),
                r2=1.0 - ss_res / max(ss_tot, 1e-12),
                resid_sd=float(np.std(y - fitted)))


# ---------------------------------------------------------------- 定义式
def struct_residual(p_win: np.ndarray, d_win: np.ndarray) -> dict:
    """`log p_ij = log 0.99 + log d²_min,i − log d²_ij` 的逐位验证。

    注意 `calculate_prob_distance` 里的 `dist` 是**平方**距离，而这里存的 `d`
    是它的平方根，所以右边是 `log dmin − 2·log d`。
    """
    n, C, _ = p_win.shape
    off = ~np.eye(C, dtype=bool)
    dmin = np.where(off[None], d_win, np.inf).min(axis=2)          # (n, C)
    lp = np.log(np.maximum(p_win, 1e-30))
    rhs = (np.log(0.99) + 2.0 * (np.log(np.maximum(dmin[:, :, None], 1e-30))
                                 - np.log(np.maximum(d_win, 1e-30))))
    r = (lp - rhs)[:, off]
    return dict(resid_sd=float(np.std(r)), resid_max=float(np.abs(r).max()),
                p_mean=float(p_win[:, off].mean()))


# ---------------------------------------------------------------- 数据
def load_design(dataset: str, n_win: int) -> dict:
    win = load(LoadSpec(dataset, seq_len=512, pred_len=96))
    meta = win["meta"]
    C, n_tr = meta["channels"], meta["n_train_rows"]
    arr = win["train"]["x"].arr[:n_tr]
    Z = (arr - arr.mean(0)) / np.maximum(arr.std(0), 1e-8)
    Dc = np.abs(np.corrcoef(Z, rowvar=False))
    np.fill_diagonal(Dc, 0.0)

    idx = np.unique(np.linspace(0, len(win["train"]["idx"]) - 1,
                                min(n_win, len(win["train"]["idx"]))).astype(int))
    X = win["train"]["x"][idx]
    n = len(idx)
    p_win = np.empty((n, C, C))
    d_win = np.empty((n, C, C))
    c_win = np.empty((n, C, C))
    for b in range(n):
        xw = X[b].T.astype(np.float64)
        p_win[b] = p_matrix(xw)
        XF = np.abs(np.fft.rfft(xw, axis=-1))
        g = XF @ XF.T
        dg = np.diag(g).copy()
        d2 = dg[:, None] + dg[None, :] - 2.0 * g
        np.fill_diagonal(d2, 0.0)
        d_win[b] = np.sqrt(np.maximum(d2, 0.0))
        zw = (xw - xw.mean(1, keepdims=True)) / np.maximum(xw.std(1, keepdims=True), 1e-8)
        cw = np.abs(zw @ zw.T / xw.shape[1])
        np.fill_diagonal(cw, 0.0)
        c_win[b] = cw
    dmin_win = np.where(np.eye(C, dtype=bool)[None], np.inf, d_win).min(axis=2)  # (n, C)
    tri = np.triu_indices(C, 1)
    return dict(dataset=dataset, C=C, p_win=p_win, d_win=d_win, c_win=c_win,
                dmin_win=dmin_win, corr=Dc, tri=tri, n_windows=n)


def flat(m: dict):
    """(窗, 对) 摊平：返回 y=log p、d、c、通道下标 i/j、逐观测 d_min,i。"""
    tri = m["tri"]
    n = m["p_win"].shape[0]
    ii = np.tile(tri[0], n)
    jj = np.tile(tri[1], n)
    y = np.log(np.maximum(m["p_win"][:, tri[0], tri[1]], 1e-12)).ravel()
    d = m["d_win"][:, tri[0], tri[1]].ravel()
    c = m["c_win"][:, tri[0], tri[1]].ravel()
    dmin = m["dmin_win"][:, tri[0]].ravel() if "dmin_win" in m else None
    ok = np.isfinite(y) & np.isfinite(d) & np.isfinite(c) & (d > 0)
    if dmin is not None:
        dmin = dmin[ok]
    return y[ok], d[ok], c[ok], ii[ok], jj[ok], dmin


def summarize(dataset: str, n_win: int, n_perm: int, n_boot: int,
              calib: bool) -> dict:
    m = load_design(dataset, n_win)
    C, tri = m["C"], m["tri"]
    y, d, c, ii, jj, dmin = flat(m)
    res = dict(dataset=dataset, channels=C, n_pairs=int(len(tri[0])),
               n_obs=int(len(y)), n_windows=m["n_windows"])

    # 1) 定义式
    res["struct"] = struct_residual(m["p_win"], m["d_win"])

    # 2) 估计器阶梯
    p_bar = m["p_win"].mean(0)
    np.fill_diagonal(p_bar, 0.0)
    d_bar = m["d_win"].mean(0)
    np.fill_diagonal(d_bar, 0.0)
    ladder = {}
    ladder["binned"] = dict(g_range=float(binned_partial(p_bar, m["corr"], d_bar)["value"]))
    for model in ("spline", "spline_ch", "struct", "struct_exact"):
        f = fit(y, d, c, ii, jj, C, model, dm=dmin)
        ladder[model] = dict(g_range=f["g_range"], r2=f["r2"], resid_sd=f["resid_sd"],
                             g_grid=f["g_grid"], grid=f["grid"])
    res["ladder"] = ladder

    # 3) 置换零分布（打乱 |corr| 的通道标签），只对 spline_ch
    rng = np.random.default_rng(7)
    null = []
    for _ in range(n_perm):
        pi = rng.permutation(C)
        cn = m["c_win"][:, pi][:, :, pi][:, tri[0], tri[1]].ravel()
        if len(cn) != len(y):
            continue
        null.append(fit(y, d, cn, ii, jj, C, "spline_ch")["g_range"])
    res["null_spline_ch"] = null
    res["p_spline_ch"] = (float(np.mean(np.abs(null) >= abs(ladder["spline_ch"]["g_range"])))
                          if null else float("nan"))

    if n_boot > 0:
        boot = []
        n = m["p_win"].shape[0]
        for _ in range(n_boot):
            j = rng.integers(0, n, n)
            pb = m["p_win"][j].mean(0)
            np.fill_diagonal(pb, 0.0)
            boot.append(fit(np.log(np.maximum(pb[tri], 1e-12)), d_bar[tri],
                            m["corr"][tri], tri[0], tri[1], C, "spline_ch",
                            dm=m["dmin_win"].mean(0)[tri[0]])["g_range"])
        res["boot"] = boot
        res["ci"] = [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]

    # 4) 校准：p × exp(β·|corr|)
    if calib:
        cal = []
        cc = m["c_win"][:, tri[0], tri[1]]
        for beta in (0.0, 0.5, 1.0, 2.0):
            yn = (np.log(np.maximum(m["p_win"][:, tri[0], tri[1]], 1e-12))
                  + beta * (cc - cc.mean())).ravel()
            ok = np.isfinite(yn) & np.isfinite(d) & np.isfinite(c)
            vals = {k: fit(yn[ok], d[ok], c[ok], ii[ok], jj[ok], C, k,
                           dm=dmin[ok] if dmin is not None else None)["g_range"]
                    for k in ("spline", "spline_ch", "struct", "struct_exact")}
            vals["beta"] = beta
            cal.append(vals)
        res["calib"] = cal
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["ETTh1", "ETTm1", "Weather", "Electricity"])
    ap.add_argument("--windows", type=int, default=200)
    ap.add_argument("--perm", type=int, default=60)
    ap.add_argument("--boot", type=int, default=30)
    ap.add_argument("--calib", action="store_true")
    ap.add_argument("--out", default=os.path.join(TAB, "partial_semiparam.json"))
    a = ap.parse_args()

    rows = []
    for ds in a.datasets:
        r = summarize(ds, a.windows, a.perm, a.boot, a.calib)
        rows.append(r)
        L = r["ladder"]
        print(f"{ds:12} C={r['channels']:3d} n_obs={r['n_obs']:8d} "
              f"定义式残差 sd={r['struct']['resid_sd']:.2e} | "
              f"g_range: binned {L['binned']['g_range']:+.3f} → "
              f"spline {L['spline']['g_range']:+.3f} (R²={L['spline']['r2']:.3f}) → "
              f"+通道 {L['spline_ch']['g_range']:+.3f} (R²={L['spline_ch']['r2']:.3f}) → "
              f"struct {L['struct']['g_range']:+.3f} (R²={L['struct']['r2']:.3f}) | "
              f"exact {L['struct_exact']['g_range']:+.2e} (R²={L['struct_exact']['r2']:.8f})",
              flush=True)
        if a.calib:
            print("    校准 g_range(β): " + "  ".join(
                f"β={q['beta']:.1f}: spline {q['spline']:+.2f}/ch {q['spline_ch']:+.2f}"
                f"/struct {q['struct']:+.2f}/exact {q['struct_exact']:+.2e}"
                for q in r["calib"]), flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print("saved", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
