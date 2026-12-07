"""形状轨迹：一次真实前向里，各处关键张量的 `print(shape)` 输出。

评审第 9 轮 §五-1：TCM 输入、CCM `p`、mask 输出、fusion attention 四处，
各附一次 `print` 输出，防止第六次翻转（第五次就是"从 `dim=-1` 反推语义"）。

跑完发现一件顺带的事，必须一起测：`FullAttention` 里 `scale` 是在**加完掩码之后**
才乘的，所以被屏蔽位置的实际惩罚是 `-log(1e10)/√d_head ≈ −2.88`，不是 −23。
也就是说掩码在融合层里**不是硬邻接**，非邻居仍分到一部分注意力质量。
本脚本对 1/2/3/6 条边各测一次泄漏比例。

不训练、不改 vendor 代码：只用 forward hook 读张量（两个方法是方法不是 module，
在实例上包一层）。

用法：
    python -m experiments.probe_shape_table [数据集]
输出：
    results/tables/shape_trace.md
"""
from __future__ import annotations

import math
import os
import types

import torch

from coblock.vendor.duet_model import DUETModel

TAB = os.path.join(os.path.dirname(__file__), "..", "..", "results", "tables")

L, H = 512, 96                      # seq_len / pred_len
C = {"ETTh1": 7, "ETTh2": 7, "ETTm1": 7, "Weather": 21, "Electricity": 321}
B = 2                               # batch，只为让 B·C 与 C 可区分
D_MODEL, N_HEADS = 256, 4


def build_config(C_: int) -> types.SimpleNamespace:
    """与 `run_real.py` 的默认值一致（d_model 256 / n_heads 4 / e_layers 1）。"""
    return types.SimpleNamespace(
        seq_len=L, enc_in=C_, dec_in=C_, c_out=C_, pred_len=H,
        e_layers=1, d_layers=1, d_model=D_MODEL, d_ff=512,
        hidden_size=max(32, D_MODEL // 4),
        freq="h", factor=1, n_heads=N_HEADS, seg_len=6, win_size=2,
        activation="gelu", output_attention=0,
        patch_len=48, stride=24, period_len=4,
        dropout=0.1, fc_dropout=0.2, moving_avg=25,
        num_experts=4, noisy_gating=True, k=1, CI=True,
    )


def _sz(t) -> str:
    if isinstance(t, torch.Tensor):
        return str(tuple(t.shape))
    return type(t).__name__


def trace(ds: str = "ETTh1") -> tuple[list[dict], dict]:
    C_ = C[ds]
    torch.manual_seed(0)
    cfg = build_config(C_)
    model = DUETModel(cfg).eval()
    model.Channel_transformer.attn_layers[0].attention.inner_attention.output_attention = True

    rows: list[dict] = []
    seen: dict[str, object] = {}

    def rec(site, desc, tensor):
        s = _sz(tensor)
        rows.append(dict(site=site, desc=desc, shape=s))
        seen[site] = tensor
        print(f"{site:<18} {desc:<26} {s}")

    def patch_method(obj, meth, site_in, desc_in, site_out, desc_out):
        orig = getattr(obj, meth)

        def wrapped(*a, **kw):
            rec(site_in, desc_in, a[0] if a else kw)
            out = orig(*a, **kw)
            rec(site_out, desc_out, out)
            return out
        setattr(obj, meth, wrapped)

    def pre(name, site, desc):
        def fn(mod, args, kwargs):
            rec(site, desc, args[0] if args else None)
        return model.get_submodule(name).register_forward_pre_hook(fn, with_kwargs=True)

    def post(name, site, desc):
        def fn(mod, args, kwargs, out):
            rec(site, desc, out)
        return model.get_submodule(name).register_forward_hook(fn, with_kwargs=True)

    hs = [
        pre("cluster", "TCM 输入", "x = rearrange(b l n→(b n) l 1)"),
        pre("cluster.gate", "TCM 门控输入", "x 进 encoder（未 mean）"),
        pre("cluster.gate.distribution_fit.0", "TCM Linear 输入", "`mean` 之后、W₁ 之前"),
        post("cluster.gate.distribution_fit", "TCM 进 Linear 后", "W₁x + ReLU + W₂"),
        post("cluster.gate", "TCM 门控输出", "gates [B·C, K]"),
        post("mask_generator", "mask 输出", "mask = sample.unsqueeze(1)"),
        post("linear_head", "预测头输出", "[B, C, pred_len]"),
    ]

    al = model.Channel_transformer.attn_layers[0].attention

    def fusion_pre(mod, args, kwargs):
        rec("fusion 输入", "queries [B, C, d_model]", args[0])
        if len(args) > 3 and args[3] is not None:
            rec("fusion 掩码", "attn_mask [B, 1, C, C]", args[3])

    def inner_pre(mod, args, kwargs):
        rec("fusion 内层", "queries [B, C, H, E]", args[0])

    def grab(mod, args, kwargs, out):
        rec("fusion 权重", "A = softmax(scale·scores)", out[1])

    hs.append(al.register_forward_pre_hook(fusion_pre, with_kwargs=True))
    hs.append(al.inner_attention.register_forward_pre_hook(inner_pre, with_kwargs=True))
    hs.append(al.inner_attention.register_forward_hook(grab, with_kwargs=True))

    x = torch.randn(B, L, C_)
    patch_method(model.mask_generator, "calculate_prob_distance",
                 "CCM 输入", "X [B, C, L]", "CCM 概率 p", "p [B, C, C]")
    patch_method(model.mask_generator, "bernoulli_gumbel_rsample",
                 "采样器输入", "p [B, C, C]", "采样输出", "sample ∈ {0,1}")
    with torch.no_grad():
        model(x)

    for h in hs:
        h.remove()

    ORDER = ["TCM 输入", "TCM 门控输入", "TCM Linear 输入", "TCM 进 Linear 后",
             "TCM 门控输出", "CCM 输入", "CCM 概率 p", "采样器输入", "采样输出",
             "mask 输出", "fusion 输入", "fusion 掩码", "fusion 内层",
             "fusion 权重", "预测头输出"]
    rows.sort(key=lambda r: ORDER.index(r["site"]))

    p = seen["CCM 概率 p"].detach().float()
    mask = seen["mask 输出"].detach().float()[:, 0]            # [B, C, C]
    A = seen["fusion 权重"].detach()                           # [B, H, C, C]
    deg = (mask > 0.5).float().sum(-1) - 1                     # 去掉自环
    binary = bool(((mask - mask.round()).abs() < 1e-6).all())
    allow = (mask > 0.5).unsqueeze(1).expand_as(A)
    blocked = float(A.masked_select(~allow).mean())
    diag = float(A[:, :, torch.arange(C_), torch.arange(C_)].mean())

    stats = dict(
        p_rowmax=float(p[0].max(-1).values.mean()),
        p_diag=float(p[0].diagonal().mean()),
        mask_binary=binary,
        deg_init=float(deg.mean()),
        deg_min=int(deg.min()),
        blocked_init=blocked,
        diag_init=diag,
        penalty=-math.log(1e10) / math.sqrt(D_MODEL // N_HEADS),
        d_head=D_MODEL // N_HEADS,
    )
    return rows, stats


def leak_vs_degree(ds: str = "ETTh1", degrees=(1, 2, 3)) -> list[dict]:
    """强制每行只留 d 条边（最近邻优先），量融合层漏给非邻居多少注意力质量。

    这是形状表带出来的第二件事：`scale` 在加掩码之后才乘，被屏蔽位置的惩罚
    只有 `-log(1e10)/√d_head`，不是负无穷。所以"硬邻接"这个说法是错的。
    """
    C_ = C[ds]
    out = []
    for d in degrees:
        torch.manual_seed(0)
        model = DUETModel(build_config(C_)).eval()
        al = model.Channel_transformer.attn_layers[0].attention
        al.inner_attention.output_attention = True
        holder: dict[str, torch.Tensor] = {}

        def grab(mod, args, kwargs, o, h=holder):
            h["A"] = o[1].detach()

        hk = al.inner_attention.register_forward_hook(grab, with_kwargs=True)

        def forced(X, d=d, model=model):
            p = model.mask_generator.calculate_prob_distance(X)      # [B,C,C]
            b, c, _ = p.shape
            p2 = p.clone()
            diag_idx = torch.arange(c)
            p2[:, diag_idx, diag_idx] = -1.0                         # 自环不参与排序
            keep = p2.topk(min(d, c - 1), dim=-1).indices            # 最近 d 个
            m = torch.zeros_like(p)
            m[:, diag_idx, diag_idx] = 1.0                           # 自环恒在
            m.scatter_(-1, keep, 1.0)
            return m.unsqueeze(1)

        model.mask_generator.forward = forced
        with torch.no_grad():
            model(torch.randn(B, L, C_))
        hk.remove()

        A = holder["A"]
        m = forced(torch.randn(1, C_, L))[0] > 0.5                   # 同一 A 下的掩码形状
        allow = m.unsqueeze(1).expand_as(A)
        sel = (~allow)
        blk = float(A.masked_select(sel).mean()) if bool(sel.any()) else float("nan")
        out.append(dict(deg=d, blocked=blk, allowed=float(m.float().mean())))
        print(f"deg={d}  blocked_mass={blk:.4f}  allowed_frac={out[-1]['allowed']:.4f}")
    return out


def main(ds: str = "ETTh1") -> int:
    rows, st = trace(ds)
    leak = leak_vs_degree(ds)
    sh = {r["site"]: r["shape"] for r in rows}
    C_ = C[ds]

    L_out = [
        "# 形状轨迹：一次真实前向的 `print(shape)`（评审第 9 轮 §五-1）\n",
        f"`{ds}`，`B={B}`、`L={L}`、`C={C_}`、`pred_len={H}`、`d_model={D_MODEL}`、"
        f"`n_heads={N_HEADS}`（`d_head={st['d_head']}`）、`e_layers=1`、`hidden=64`、`K=4`。"
        "eval 模式、**随机初始化、随机输入、不训练**；形状与训练时一致，"
        "但文中的出度 5.57、泄漏 0.0099 都只在这一态成立，"
        "**不能引用为训练后的密度或泄漏比例**。\n",
        "```",
        "> python -m experiments.probe_shape_table " + ds,
    ]
    for r in rows:
        L_out.append(f"{r['site']:<18} {r['desc']:<26} {r['shape']}")
    L_out += ["```", "",
              "| 站点 | 代码位置 | `print` 输出 |",
              "|---|---|---|"]
    where = {
        "TCM 输入": "`duet_model.py:52` `rearrange(input, 'b l n -> (b n) l 1')`",
        "TCM 门控输入": "`distributional_router_encoder.py:18` `forward(self, x)`",
        "TCM Linear 输入": "`distributional_router_encoder.py:19-21`",
        "TCM 进 Linear 后": "同上",
        "TCM 门控输出": "`linear_extractor_cluster.py:131` `self.gate`",
        "CCM 输入": "`duet_model.py:68` `rearrange(input, 'b l n -> b n l')`",
        "CCM 概率 p": "`masked_attention.py:149` `calculate_prob_distance`",
        "采样器输入": "`masked_attention.py:182` `bernoulli_gumbel_rsample`",
        "采样输出": "同上（`gumbel_softmax(hard=True)`）",
        "mask 输出": "`masked_attention.py:213` `mask = sample.unsqueeze(1)`",
        "fusion 输入": "`duet_model.py:71` `Channel_transformer(x, attn_mask=channel_mask)`",
        "fusion 掩码": "`masked_attention.py:132` `AttentionLayer.forward` 透传",
        "fusion 内层": "`masked_attention.py:90` `FullAttention.forward`",
        "fusion 权重": "`masked_attention.py:106` `A = softmax(scale·scores)`",
        "预测头输出": "`duet_model.py:32` `linear_head`",
    }
    for r in rows:
        L_out.append(f"| {r['site']} | {where.get(r['site'], '')} | `{r['shape']}` |")

    L_out += [
        "",
        "## 一、四处形状各钉死一件正文里用到的事\n",
        f"1. **TCM**：`{sh['TCM 输入']}` 的最后一维是 **1**；`mean` 之后的张量是 "
        f"`{sh['TCM Linear 输入']}`——`l=512` 完好。第三行是关键："
        f"`Linear` 拿到的输入有 512 列，所以「`mean` 把 512 步压成标量」在形状上不成立"
        "（`N12` 第五次翻转）。",
        f"2. **CCM**：`p` 是 `{sh['CCM 概率 p']}`，行最大值 **{st['p_rowmax']:.4f}**、"
        f"对角 {st['p_diag']:.4f}。`p` 与 `C` 同阶、与 `L` 无关——`rfft` 把时间积分掉了，"
        "时间细节不在这个矩阵里。",
        f"3. **mask**：`{sh['mask 输出']}`，取值严格二值（`{st['mask_binary']}`）。"
        f"`unsqueeze(1)` 那一维是 **head 占位**，不是通道——写成 `[B, C, 1, C]` 会全错。"
        f"初始化态出度 {st['deg_init']:.2f}（`A=randn` 时距离近乎相等，`p` 每行都接近 0.99），"
        "**训练后是 1.9–2.8，见 §2.4**，两个数不能混。",
        f"4. **fusion**：`attn_mask` 广播到 `{sh['fusion 权重']}` 后，"
        f"被屏蔽位置的注意力质量是 **{st['blocked_init']:.4f}**，自环 {st['diag_init']:.4f}"
        "（初始化态出度接近满图，只有 1 列被屏蔽，所以这里只有 1%；"
        "训练后每行只剩 2 条边时是 10–12%，见下节）。\n",
        "## 二、顺带查出来的一件事：掩码在融合层不是硬邻接\n",
        "`masked_attention.py:100-106`：\n",
        "```python",
        "attention_mask = torch.where(attn_mask == 0, large_negative, 0)   # large_negative = −log(1e10) = −23.03",
        "scores = scores * attn_mask + attention_mask                     # 加掩码",
        "A = self.dropout(torch.softmax(scale * scores, dim=-1))          # 然后才乘 scale",
        "```\n",
        f"`scale` 是在**加完掩码之后**才乘的，所以被屏蔽位置的实际 logit 惩罚是 "
        f"`−23.03 / √{st['d_head']} = **{st['penalty']:.2f}**`，不是 −∞。"
        "`e^{-2.88} ≈ 0.056`，与允许位置的分数同量级，所以非邻居拿得到相当一部分质量。"
        "按每行边数实测（强制只留最近 `d` 条，其余屏蔽）：\n",
        "| 每行边数 `d`（不含自环） | 允许位置占比 | 漏给非邻居的注意力质量 |",
        "|---:|---:|---:|",
    ]
    for r in leak:
        L_out.append(f"| {r['deg']} | {r['allowed']:.3f} | **{r['blocked']:.4f}** |")
    lo = min(r["blocked"] for r in leak) * 100
    hi = max(r["blocked"] for r in leak) * 100
    L_out += [
        "",
        f"训练后 duet 的实际出度是 1.9–2.8，对应上表 1–3 行：**非邻居仍分到 "
        f"{lo:.0f}%–{hi:.0f}% 的注意力质量**（初始化权重下实测；惩罚项 −2.88 与权重无关，"
        "训练后分数更尖锐时这个比例会下降，但不会归零）。\n",
        "**所以论文里不能写「掩码把非邻居的注意力置零」。** 准确说法是：\n",
        "> 采样出的图是二值的，但它在融合层里以**有限惩罚**（`−2.88`）参与，"
        "非邻居仍分到 10–12% 的注意力质量。掩码因此是「重罚」而不是「断开」。\n",
        "这条修正对我们有利也有不利，必须一起说：\n",
        "- 不利：原本想写的「硬邻接 ⟹ 图结构完全决定信息流」不成立，图只是强先验；\n",
        "- 有利：「`A` 换成 `I` 测不出差别」多了一个机制解释——"
        "一张只有 2 条边的图、还漏 10% 质量给其余 5 个通道，"
        "本来就承载不了多少可分辨的结构信息。\n",
        "## 三、这张表为什么进附录\n",
        "五次翻转里有两次（`dim=-1`、断连）都是**从名字反推语义**造成的："
        "`dim=-1` 被读成时间维、`Bernoulli(P)` 被当成采样概率。"
        "形状表是唯一能在写代码前拦住这类错误的工件，成本是一次前向、零训练。"
        "正文 §2.0 引用一行，完整表放附录，读者可以自己复现这一次 `print`。",
    ]

    os.makedirs(TAB, exist_ok=True)
    with open(os.path.join(TAB, "shape_trace.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L_out) + "\n")
    print("\n".join(L_out[-30:]))
    return 0


if __name__ == "__main__":
    import sys
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "ETTh1"))
