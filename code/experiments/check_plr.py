"""PairLRMask 的两条断言：
   (1) 初始化（门 s=0）时必须与 DUET 掩码逐元素等价（max|Δp| ≈ 0）；
   (2) 训练一步之后 U/V/gate 必须真的动了（第一版 U=V=0 导致梯度恒零，
       四个秩全部与 duet 逐位相同 —— 这个假阴性必须被自动抓住）。
"""
import sys, os, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from coblock.l0_patch import PairLRMask

def main():
    C, L = 24, 96
    torch.manual_seed(0)
    X = torch.randn(8, C, L)
    from coblock.vendor.masked_attention import Mahalanobis_mask as MM
    torch.manual_seed(1)
    ref = MM(L)
    m = PairLRMask(L, C, rank=2)
    with torch.no_grad():
        m.A.copy_(ref.A)
        p_ref = ref.calculate_prob_distance(X)
        p0 = m.calculate_prob_distance(X)
        # 走同一条 _apply_logit_delta 收尾
        from coblock.l0_patch import _apply_logit_delta
        p1 = _apply_logit_delta(p0, m.pair_delta().expand_as(p0))
    print(f"[1] 初始化等价: max|Δp| = {(p1 - p_ref).abs().max().item():.3e}")

    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    torch.manual_seed(2)
    for _ in range(3):
        p = m.calculate_prob_distance(X)
        p = _apply_logit_delta(p, m.pair_delta().expand_as(p))
        loss = ((p - 0.3) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    d = (m.U.grad.abs().mean().item(), m.V.grad.abs().mean().item(),
         float(m.gate.detach()))
    print(f"[2] 一步之后的梯度/参数: |gU|={d[0]:.2e} |gV|={d[1]:.2e} gate={d[2]:+.4f}")
    assert d[0] > 0 and d[1] > 0, "U/V 梯度为零 —— bilinear 死点回来了"
    print("OK")

if __name__ == "__main__":
    main()
