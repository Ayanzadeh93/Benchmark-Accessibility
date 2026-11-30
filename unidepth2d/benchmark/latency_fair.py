"""Same-rig, same-protocol latency: b20dws v2 (3 seeds) vs DepthART S/B/L (indoor metric).

Why a separate script: benchmark/fps_bench.py reports a mean only and times each model alone.
For the paper we need a protocol a reviewer can check, identical for every model:

  * one GPU, this machine (name / driver / torch / CUDA recorded in the output);
  * batch 1, the SAME 640x480 RGB uint8 frame (seed 0) and the SAME intrinsics for every model;
  * both models run at their native 480x640 network input (v2 train_size, DepthART's own
    lower-bound resize to a multiple of 32), so no model gets a smaller input;
  * precisions: fp32 with TF32 OFF (DepthART paper protocol) and fp16 autocast;
    cudnn.benchmark off for all;
  * scopes:
      model = network forward only (pre-made GPU tensors), CUDA-event timed per call;
      e2e   = uint8 numpy frame on CPU -> the model's own preprocessing -> H2D -> forward ->
              resize to 480x640 -> D2H, wall-clock with sync (what an app pays per frame);
  * 50 warm-up calls, then ITERS timed calls per round, ROUNDS rounds with the model order
    rotated each round (spreads thermal / clock drift over all models);
  * median, p90, mean, std over all timed calls; GPU temperature and SM clock logged per round.

DepthART fairness note: its fast selective-scan CUDA kernel is not built on this machine (no MSVC;
building needs downloads), so its scan runs through the repo's pure-PyTorch reference path. We
therefore also time "DepthART-x scan=0": the scan replaced by a zero tensor of the right shape.
That is a LOWER BOUND on DepthART with any scan kernel (a kernel cannot take < 0 ms); its outputs
are meaningless and only its time is used. v2 is fairly compared against BOTH numbers.

  python -m benchmark.latency_fair --out outputs/latency_fair.json
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import statistics
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H, W = 480, 640
K = np.array([[518.86, 0, 325.58], [0, 519.47, 253.74], [0, 0, 1]], dtype=np.float64)  # NYU-like
WARMUP = 50


def gpu_state():
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,power.draw,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
        t, c, p, u = [x.strip() for x in q.split(",")]
        return {"temp_c": t, "sm_mhz": c, "power_w": p, "util_pct": u}
    except Exception as e:  # noqa: BLE001
        return {"err": str(e)[:80]}


class V2:
    def __init__(self, seed, device):
        from benchmark.run_bench import StudentModelRunner
        self.r = StudentModelRunner(os.path.join(ROOT, "outputs", "checkpoints", f"b20dws_v2_s{seed}_last",
                                                 "best.pt"), device)
        self.name = f"b20dws-v2-s{seed}"
        self.params = sum(p.numel() for p in self.r.model.parameters()) / 1e6
        self.device = device
        import cv2
        rz = cv2.resize(FRAME, (self.r.tw, self.r.th), interpolation=cv2.INTER_AREA)
        rz = (rz.astype(np.float32) / 255.0 - self.r.mean) / self.r.std
        self.t = torch.from_numpy(np.ascontiguousarray(rz.transpose(2, 0, 1)))[None].to(device)
        self.k = torch.tensor([[K[0, 0] / W, K[1, 1] / H, K[0, 2] / W, K[1, 2] / H]],
                              dtype=torch.float32, device=device)
        self.input = f"{self.r.tw}x{self.r.th}"

    def forward(self):
        return self.r.model.infer_metres(self.t, self.k)

    def e2e(self):
        d = self.r.predict(FRAME, K)["depth"]           # resize+normalise, H2D, forward, D2H
        if d.shape != (H, W):                           # train_size == 480x640: no-op today
            import cv2
            d = cv2.resize(d, (W, H), interpolation=cv2.INTER_LINEAR)
        return d


class DA:
    def __init__(self, size, device, scan_zero=False):
        from benchmark.run_bench import DepthARTMetric
        self.r = DepthARTMetric(f"depthart-{size}", device)
        self.name = f"depthart-{size}" + (" scan=0" if scan_zero else "")
        self.params = sum(p.numel() for p in self.r.model.parameters()) / 1e6
        self.scan_zero = scan_zero
        bgr = np.ascontiguousarray(FRAME[..., ::-1])
        Kf = self.r._make_K(float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
        t, Kt = self.r._preprocess(bgr, Kf, 640, 480)
        self.t, self.Kt = t.to(device), Kt.to(device)
        self.input = f"{t.shape[-1]}x{t.shape[-2]}"
        self._tvim = [m for n, m in sys.modules.items() if n.endswith("tvimblock") and
                      hasattr(m, "selective_scan_reference")]
        if not self._tvim:
            raise RuntimeError("DepthART tvimblock module not found")
        self._ref = self._tvim[0].selective_scan_reference

    def _patch(self):
        z = (lambda u, *a, **k: torch.zeros_like(u)) if self.scan_zero else self._ref
        for m in self._tvim:
            m.selective_scan_reference = z

    def forward(self):
        self._patch()
        return self.r.model(self.t, self.Kt)

    def e2e(self):
        self._patch()
        return self.r.predict(FRAME, K)["depth"]


def time_model(m, scope, prec, iters):
    use_amp = prec == "fp16"
    fn = m.forward if scope == "model" else m.e2e
    out = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        for _ in range(WARMUP):
            fn()
        torch.cuda.synchronize()
        if scope == "model":
            for _ in range(iters):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); fn(); b.record(); b.synchronize()
                out.append(a.elapsed_time(b))
        else:
            for _ in range(iters):
                t0 = time.perf_counter(); fn(); torch.cuda.synchronize()
                out.append((time.perf_counter() - t0) * 1000)
    return out


def summ(v):
    s = sorted(v)
    return {"median_ms": round(statistics.median(s), 2), "p90_ms": round(s[int(0.9 * (len(s) - 1))], 2),
            "mean_ms": round(statistics.fmean(s), 2), "std_ms": round(statistics.pstdev(s), 2), "n": len(s)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "latency_fair.json"))
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(0)
    global FRAME
    FRAME = np.random.default_rng(0).integers(0, 256, (H, W, 3), dtype=np.uint8)
    dev = "cuda"
    models = [V2(s, dev) for s in range(3)]
    for sz in "sbl":
        models += [DA(sz, dev), DA(sz, dev, scan_zero=True)]
    samples = {(m.name, sc, p): [] for m in models for sc in ("model", "e2e") for p in ("fp32", "fp16")}
    rounds = []
    for r in range(args.rounds):
        order = models[r % len(models):] + models[:r % len(models)]
        rounds.append({"round": r, "start": gpu_state()})
        for m in order:
            for p in ("fp32", "fp16"):
                for sc in ("model", "e2e"):
                    try:
                        samples[(m.name, sc, p)] += time_model(m, sc, p, args.iters)
                    except Exception as e:  # noqa: BLE001
                        print(f"[fail] {m.name} {sc} {p}: {type(e).__name__}: {str(e)[:160]}", flush=True)
            print(f"round {r} {m.name} done", flush=True)
        rounds[-1]["end"] = gpu_state()
    rows = []
    for m in models:
        for p in ("fp32", "fp16"):
            for sc in ("model", "e2e"):
                v = samples[(m.name, sc, p)]
                if v:
                    rows.append({"model": m.name, "params_M": round(m.params, 2), "input": m.input,
                                 "precision": p, "scope": sc, **summ(v)})
    env = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
           "driver": subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                    capture_output=True, text=True).stdout.strip(),
           "batch": 1, "frame": f"{W}x{H} uint8 RGB, seed 0", "tf32": False, "cudnn_benchmark": False,
           "warmup": WARMUP, "iters_per_round": args.iters, "rounds": args.rounds,
           "depthart_scan": "pure-PyTorch reference (CUDA kernel not built); 'scan=0' = lower bound",
           "date": _dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "gpu_rounds": rounds}
    json.dump({"env": env, "rows": rows}, open(args.out, "w"), indent=2)
    print(f"\n{env['gpu']} | torch {env['torch']} | batch 1 | {env['frame']}")
    print(f"{'model':20s} {'params':>7s} {'prec':>5s} {'scope':>6s} {'median':>8s} {'p90':>8s} {'mean':>8s}")
    for x in rows:
        print(f"{x['model']:20s} {x['params_M']:7.2f} {x['precision']:>5s} {x['scope']:>6s} "
              f"{x['median_ms']:8.2f} {x['p90_ms']:8.2f} {x['mean_ms']:8.2f}")
    print("wrote", args.out)


FRAME = None
if __name__ == "__main__":
    main()
