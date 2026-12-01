"""Upload training curves (all loss terms) and evaluation results to Weights & Biases.

Reads what the runs already wrote to disk; never touches training or the GPU, so it is safe to run
while the ablation queue is training.

  python -m scripts.wandb_sync --once      # upload everything finished so far + current run, then exit
  python -m scripts.wandb_sync --follow    # keep going: stream the running run, close each run when its
                                           # eval finishes, stop after ABL_ALLDONE

What goes up (project --project, default "UnidepthV2+", same as distill/train.py):
  * one W&B run per ablation run in outputs/ablation_b20.log (group "ablation_b20dws"):
      - train/<term>   running mean of every loss term (silog, prox_silog, grad, eg_ssi, scale_head,
                       s_hat_err, trim_frac, pad_frac, total, ...) every 50 iterations, x = global iteration
      - lr
      - val/absrel_mixed, val/absrel_<source>, val/absrel_select_<metric>, epoch_seconds (per epoch)
      - summary eval/<dataset>/<metric> (δ1, AbsRel, RMSE, δ1-SI, bF1 v2) + a table, + the result JSONs
        as an artifact
  * one "results snapshot" run (group "results") with every result JSON in results_bench /
    results_ablation / results_expanded / results_bf1v2 as one table, plus docs/FINAL_RESULTS.md and
    docs/EXPANDED_WORK.md. Re-sent after each ablation run finishes (new artifact version).
Credentials come from the machine's wandb login (netrc), never from the repo.
State: outputs/wandb_sync_state.json (what is already uploaded, so re-runs do not duplicate).
"""
from __future__ import annotations

import argparse
import ast
import glob
import json
import os
import re
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "outputs", "ablation_b20.log")
STATE = os.path.join(ROOT, "outputs", "wandb_sync_state.json")
CKPT = os.path.join(ROOT, "outputs", "checkpoints")
RES_DIRS = ["results_bench", "results_ablation", "results_expanded/noK", "results_bf1v2", "results_v2",
            "results_depthart"]
DATASETS = ["ibims", "nyu-filled", "diode", "eth3d", "sun-raw"]
METRICS = ["d1", "d2", "d3", "arel", "sqrel", "rmse", "rmse_log", "silog", "d1_si"]
FULL = "s4,s5,ray,range,prox,ownar,fov,cstm,dsh,trim,dws4,selgt".split(",")

RE_START = re.compile(r"^\[(.+?)\] START (\S+) recipe=(\S+)\s*(.*)$")
RE_END = re.compile(r"^\[(.+?)\] END train (\S+) rc=(\d+)")
RE_DONE = re.compile(r"^\[(.+?)\] EVAL_DONE (\S+)\s*$")
RE_FAIL = re.compile(r"^\[(.+?)\] FAILED (\S+)\s*$")
RE_IT = re.compile(r"^  e(\d+) it(\d+)/(\d+) (\{.*?\}) lr=([0-9.eE+-]+)")
RE_EP = re.compile(r"^\[epoch (\d+)\] val AbsRel=([0-9.]+) \(EMA\) per-source=(\{.*?\}) "
                   r"select\[(\w+)\]=([0-9.]+)\s+\((\d+)s\)")


def load_state():
    if os.path.exists(STATE):
        return json.load(open(STATE, encoding="utf-8"))
    return {}


def save_state(s):
    tmp = STATE + ".tmp"
    json.dump(s, open(tmp, "w", encoding="utf-8"), indent=2)
    os.replace(tmp, STATE)


def parse_log():
    """-> (ordered list of run dicts, all_done flag)."""
    runs, cur, all_done = [], None, False
    if not os.path.exists(LOG):
        return runs, all_done
    for line in open(LOG, encoding="utf-8", errors="replace"):
        line = line.rstrip("\n")
        m = RE_START.match(line)
        if m:
            cur = {"name": m.group(2), "start": m.group(1), "recipe": m.group(3).split(","),
                   "extra": m.group(4).strip(), "points": {}, "train_done": None, "eval_done": False,
                   "failed": False}
            runs.append(cur)
            continue
        if "ABL_ALLDONE" in line:
            all_done = True
            continue
        if cur is None:
            continue
        m = RE_IT.match(line)
        if m:
            e, it, n = int(m.group(1)), int(m.group(2)), int(m.group(3))
            step = e * n + it
            d = cur["points"].setdefault(step, {})
            d.update({f"train/{k}": float(v) for k, v in ast.literal_eval(m.group(4)).items()})
            d["lr"] = float(m.group(5))
            d["epoch_float"] = e + it / n
            cur["iters_per_epoch"] = n
            continue
        m = RE_EP.match(line)
        if m and "iters_per_epoch" in cur:
            e, n = int(m.group(1)), cur["iters_per_epoch"]
            d = cur["points"].setdefault((e + 1) * n, {})
            d.update({"epoch": e, "val/absrel_mixed": float(m.group(2)),
                      f"val/absrel_select_{m.group(4)}": float(m.group(5)),
                      "epoch_seconds": float(m.group(6))})
            d.update({f"val/absrel_{k}": float(v) for k, v in ast.literal_eval(m.group(3)).items()})
            continue
        m = RE_END.match(line)
        if m and m.group(2) == cur["name"]:
            cur["train_done"] = int(m.group(3))
            continue
        m = RE_DONE.match(line)
        if m and m.group(2) == cur["name"]:
            cur["eval_done"] = True
            continue
        m = RE_FAIL.match(line)
        if m and m.group(2) == cur["name"]:
            cur["failed"] = True
    return runs, all_done


def depth_block(path):
    j = json.load(open(path, encoding="utf-8"))
    out = dict(j.get("depth") or {})
    agg = (j.get("boundary_f1") or {}).get("aggregate") or {}
    v2 = (agg.get("bf1_si_v2") or {}).get("bf1")
    if v2 is not None:
        out["bf1_v2"] = v2
    return out


def eval_files(name):
    return {ds: p for ds in DATASETS
            for p in [os.path.join(ROOT, "results_ablation", f"{ds}__student-abl_{name}_last.json")]
            if os.path.exists(p)}


def open_run(wandb, project, r, rid):
    removed = [t for t in FULL if t not in r["recipe"]]
    if "--mix" in r["extra"]:
        removed.append("own")
    return wandb.init(
        project=project, id=rid, name=f"abl_{r['name']}", resume="allow", group="ablation_b20dws",
        job_type="train+eval", tags=["ablation", "b20dws", r["name"]] + [f"removed:{x}" for x in removed],
        config={"run": r["name"], "recipe": r["recipe"], "removed": removed, "extra_args": r["extra"],
                "backbone": "efficientvit_b1.r224_in1k", "epochs": 40, "params_M": 5.04,
                "mix": "nyu:0.67,sun:0.33" if "--mix" in r["extra"] else "own:0.4,nyu:0.4,sun:0.2",
                "started": r["start"], "source_log": "outputs/ablation_b20.log"},
        settings=wandb.Settings(silent=True), reinit="create_new")


def push_points(run, r, st):
    last = st.get("last_step", -1)
    for step in sorted(k for k in r["points"] if k > last):
        run.log(r["points"][step], step=step)
        last = step
    st["last_step"] = last


def finish_eval(wandb, run, r):
    files = eval_files(r["name"])
    rows = []
    for ds, p in files.items():
        m = depth_block(p)
        for k in METRICS + ["bf1_v2"]:
            if m.get(k) is not None:
                run.summary[f"eval/{ds}/{k}"] = m[k]
        rows.append([ds] + [m.get(k) for k in ["d1", "arel", "rmse", "d1_si", "bf1_v2"]])
    if rows:
        run.log({"eval/table": wandb.Table(columns=["dataset", "d1", "arel", "rmse", "d1_si", "bf1_v2"],
                                           data=rows)})
        art = wandb.Artifact(f"eval-abl_{r['name']}", type="eval-results")
        for p in files.values():
            art.add_file(p)
        run.log_artifact(art)
    ts = os.path.join(CKPT, f"abl_{r['name']}", "train_summary.json")
    if os.path.exists(ts):
        run.summary["best_val_absrel"] = json.load(open(ts, encoding="utf-8")).get("best_val_absrel")
    run.summary["status"] = "failed" if r["failed"] else "done"


def results_snapshot(wandb, project, tag):
    rows = []
    for d in RES_DIRS:
        for p in sorted(glob.glob(os.path.join(ROOT, d, "*__*.json"))):
            base = os.path.basename(p)[:-5]
            if "per_image" in base or base.startswith("summary"):
                continue
            ds, _, model = base.partition("__")
            try:
                m = depth_block(p)
            except Exception:
                continue
            if not m:
                continue
            rows.append([d, ds, model] + [m.get(k) for k in ["d1", "arel", "rmse", "d1_si", "bf1_v2"]])
    run = wandb.init(project=project, name=f"results_snapshot_{tag}", group="results", job_type="results",
                     tags=["results"], settings=wandb.Settings(silent=True), reinit="create_new")
    run.log({"all_results": wandb.Table(columns=["source", "dataset", "model", "d1", "arel", "rmse",
                                                 "d1_si", "bf1_v2"], data=rows)})
    art = wandb.Artifact("results_tables", type="results")
    for f in ["docs/FINAL_RESULTS.md", "docs/EXPANDED_WORK.md", "docs/B20DWS_V1_FREEZE.md",
              "docs/B20DWS_V2_IMPROVED_PLAN.md", "results_ablation/summary.csv",
              "results_depthart/summary.csv", "outputs/v2_vs_depthart.txt", "outputs/latency_fair.json",
              "docs/figures/fig_acc_vs_params.png", "docs/figures/fig_scale_vs_shape.png",
              "docs/figures/fig_latency.png", "docs/RANGE_RESULTS.md", "docs/figures/fig_range.png",
              "docs/KPERT_RESULTS.md", "docs/figures/fig_kpert.png",
              "docs/CORRECTION_RESULTS.md", "docs/figures/fig_correction.png",
              "docs/ANCHOR_SIM_RESULTS.md", "docs/figures/fig_anchor_sim.png",
              "docs/V2C_RESULTS.md", "docs/figures/fig_v2c.png",
              "reports/Close range metric depth improvement.md"]:
        if os.path.exists(os.path.join(ROOT, f)):
            art.add_file(os.path.join(ROOT, f), name=f)
    run.log_artifact(art)
    run.finish()
    return len(rows)


# Older training runs that distill/train.py logged to W&B itself (before the ablation queue, which runs
# with --no-wandb). Their eval results live in results_bench/ under these file tags.
OLD_RUNS = {"b20dws": "student-b20dws_last", "b20core": "student-b20core_last", "b10": "student-b10_last",
            # v2 (scripts/run_v2.sh): train.py logs training live; eval is attached here once results_v2 exists
            **{f"b20dws-v2-s{s}": f"student-b20dws_v2_s{s}_last" for s in range(3)}}


def attach_old_evals(wandb, project, state):
    """Add eval/<dataset>/<metric> summary keys + result-JSON artifact to the existing W&B training
    runs listed in OLD_RUNS (additive only: history is not touched)."""
    api = wandb.Api(timeout=60)
    done = state.setdefault("_old_attached", [])
    for wb_run in api.runs(f"{api.default_entity}/{project}"):
        name = wb_run.name
        if name not in OLD_RUNS or name in done:
            continue
        files = {ds: p for ds in DATASETS for d in ["results_bench", "results_bf1v2", "results_v2"]
                 for p in [os.path.join(ROOT, d, f"{ds}__{OLD_RUNS[name]}.json")] if os.path.exists(p)}
        if not files:
            continue
        run = wandb.init(project=project, id=wb_run.id, resume="must", settings=wandb.Settings(silent=True), reinit="create_new")
        for ds, p in files.items():
            m = depth_block(p)
            for k in METRICS + ["bf1_v2"]:
                if m.get(k) is not None:
                    run.summary[f"eval/{ds}/{k}"] = m[k]
        art = wandb.Artifact(f"eval-{name}", type="eval-results")
        for p in files.values():
            art.add_file(p)
        run.log_artifact(art)
        run.finish()
        done.append(name)
        save_state(state)
        print(f"attached eval to existing run {name} ({len(files)} files)", flush=True)


def sync_pass(wandb, project, state):
    """One pass. Returns (active_run_or_None, number_of_runs_closed_this_pass)."""
    runs, all_done = parse_log()
    closed = 0
    for r in runs:
        st = state.setdefault(r["name"], {"id": f"abl-{r['name']}-{r['start'][:10]}", "finished": False})
        if st["finished"]:
            continue
        run = open_run(wandb, project, r, st["id"])
        push_points(run, r, st)
        if r["eval_done"] or r["failed"]:
            finish_eval(wandb, run, r)
            run.finish()
            st["finished"] = True
            closed += 1
            save_state(state)
            print(f"closed abl_{r['name']} (last step {st['last_step']})", flush=True)
            continue
        save_state(state)
        print(f"streaming abl_{r['name']} (last step {st['last_step']})", flush=True)
        return run, closed, all_done   # the one in-progress run stays open
    return None, closed, all_done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="UnidepthV2+")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--once", action="store_true")
    g.add_argument("--follow", action="store_true")
    ap.add_argument("--poll", type=int, default=120, help="seconds between log polls in --follow")
    args = ap.parse_args()
    import wandb

    state = load_state()
    try:
        attach_old_evals(wandb, args.project, state)
    except Exception as e:                       # never block the main sync on this
        print(f"attach_old_evals skipped ({e})", flush=True)
    run, closed, all_done = sync_pass(wandb, args.project, state)
    n = results_snapshot(wandb, args.project, time.strftime("%Y%m%d_%H%M")) if (closed or args.once) else 0
    if n:
        print(f"results snapshot: {n} rows", flush=True)
    if args.once:
        if run is not None:
            run.finish()
        return
    while True:
        time.sleep(args.poll)
        runs, all_done = parse_log()
        if run is not None:
            name = run.config["run"]
            r = next(x for x in runs if x["name"] == name)
            push_points(run, r, state[name])
            save_state(state)
            if not (r["eval_done"] or r["failed"]):
                continue
            finish_eval(wandb, run, r)
            run.finish()
            state[name]["finished"] = True
            save_state(state)
            print(f"closed abl_{name}", flush=True)
            results_snapshot(wandb, args.project, time.strftime("%Y%m%d_%H%M"))
            run = None
        run, closed, all_done = sync_pass(wandb, args.project, state)
        if closed:
            results_snapshot(wandb, args.project, time.strftime("%Y%m%d_%H%M"))
        if run is None and all_done:
            print("ABL_ALLDONE seen and everything uploaded; exiting.", flush=True)
            return


if __name__ == "__main__":
    main()
