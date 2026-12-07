"""探针：确认训练期 z 抖动只翻转指定比例的通道，且 eval 模式不抖。

抖动如果没生效，j5 / j10 两臂会与 ss 逐位相同，实验就白跑；
如果 eval 也抖，评估会带噪声，IG 的方差被放大。
两件事都要在开跑前看数字，而不是看 loss。
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from coblock.l0_patch import DUETL0Model                       # noqa: E402
from synth.generator import MechDataConfig, generate, make_windows  # noqa: E402

sys.path.insert(0, HERE)
from run_l0_diagnosis import build_config                      # noqa: E402


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = build_config(24, 96, 12, 2)
    cfg.router_tail = 16
    cfg.router_scales = None

    d = generate(MechDataConfig(T=30000, C=24, K=2, L=96, H=12, alpha=1.0, beta=1.0, seed=1))
    w = make_windows(d["x"], d["regime"], 96, 12, n_train=8000, n_val=1000,
                     n_test=500, seed=1)
    xb = torch.from_numpy(w["test"]["x"][:64]).to(dev)

    model = DUETL0Model(cfg, mask_mode="mpair_ss").to(dev)
    sd = torch.load(os.path.join(HERE, "../../results/ckpt/ss16_s1.pt"), map_location=dev)
    model.mech_router.load_state_dict(sd["state_dict"])
    for p in model.mech_router.parameters():
        p.requires_grad_(False)
    model._frozen_router = True

    with torch.no_grad():
        model.eval()
        model.z_jitter = 0.0
        model(xb)
        ref = model.last_z.argmax(-1)

        print(f"[eval] jitter=0.05 时是否抖动：", end=" ")
        model.z_jitter = 0.05
        model(xb)
        same = (model.last_z.argmax(-1) == ref).float().mean().item()
        print(f"一致率 {same:.4f}（应为 1.0000）")

        for p in (0.0, 0.05, 0.10, 0.20):
            flips = []
            for _ in range(5):
                model.train()
                model.z_jitter = p
                model(xb)
                z = model.last_z.argmax(-1)
                flips.append((z != ref).float().mean().item())
            print(f"[train] jitter={p:.2f}: 通道翻转率 {np.mean(flips):.4f} "
                  f"± {np.std(flips):.4f}（应≈{p:.2f}）")

        # 抖动是否真的改变了掩码（而不只是 last_z 的记录）。
        # 注意：g 全零时掩码与 z 无关（MetricMask 的 g ≡ 0），必须先让 g 非零，
        # 否则这里会得到 0.000% 的假阴性——初始化时 w=0 是刻意为之，不是 bug。
        for prm, v in ((model.mask_generator.w_sym, 0.8),
                       (model.mask_generator.w_lin, 0.4)):
            prm.data.fill_(v)
        model.train()
        model.z_jitter = 0.0
        model(xb)
        m0 = model.mask_generator.last_mask.clone()
        model.z_jitter = 0.20
        model(xb)
        m1 = model.mask_generator.last_mask
        rel = (m1 - m0).abs().mean().item() / m0.mean().item()
        print(f"[train] jitter=0.20 使掩码平均相对变化 {rel:.3%}（应 > 0）")


if __name__ == "__main__":
    main()
