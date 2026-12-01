"""v2-correction guard rail: WiSE-FT weight interpolation (Wortsman et al., CVPR 2022) between the base
model (b20dws v2) and a fine-tune of it: theta = (1 - alpha) * theta_base + alpha * theta_ft.
Float tensors are interpolated; integer buffers (e.g. BN num_batches_tracked) are taken from the fine-tune.
Both checkpoints must share the architecture (same cfg). alpha must be chosen on dev data only
(ARKit dev videos / own-val / NYU-SUN val), never on IBims/DIODE/ETH3D.

  python -m scripts.wise_ft --base <v2 best.pt> --ft <arm last.pt> --alpha 0.5 --out outputs/checkpoints/<name>/best.pt
"""
import argparse, os

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--ft", required=True)
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    B = torch.load(a.base, map_location="cpu", weights_only=False)
    F = torch.load(a.ft, map_location="cpu", weights_only=False)
    sb, sf = B["model"], F["model"]
    assert sb.keys() == sf.keys(), "architectures differ"
    out = {}
    for k, vf in sf.items():
        vb = sb[k]
        out[k] = ((1 - a.alpha) * vb.float() + a.alpha * vf.float()).to(vf.dtype) if vf.is_floating_point() else vf
    ck = dict(F)
    ck["model"] = out
    ck["wise_ft"] = {"base": a.base, "ft": a.ft, "alpha": a.alpha}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    torch.save(ck, a.out)
    print(f"wrote {a.out} (alpha={a.alpha})")


if __name__ == "__main__":
    main()
