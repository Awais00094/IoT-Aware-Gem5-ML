#!/usr/bin/env python3
"""
scripts/run_sweeps.py
Automated gem5 SE-mode parameter sweep for IoT design-space exploration.

Iterates over core types, clock frequencies, cache sizes, and workload kernels,
launches gem5 as a subprocess, and organizes stats output per configuration.

Usage:
    python scripts/run_sweeps.py \
        --gem5-bin /path/to/gem5.opt \
        --repo-root /path/to/configs/IOT_Springer \
        --cpu-type MinorCPU \
        --cores M0 M3 M4 M7 \
        --freqs 10 50 100 200 \
        --caches 4 16 64 \
        --workloads fir_filter_m4 pid_control_m3 fft_analysis_m4 \
        --output results/sweep_output/ \
        --jobs 4

Note: --repo-root must point at the directory containing configs/iot_se.py
and workloads/bin/ (e.g. configs/IOT_Springer/), since gem5 is invoked with
this as its working directory and iot_se.py's --cmd path is resolved
relative to it. Workload binaries must be pre-built with the ISA-suffixed
naming convention in WORKLOAD_CORE_MAP below (e.g. fir_filter_m0 compiled
for cortex-m0, fir_filter_m4 compiled for cortex-m4) - ARM Thumb ISAs are
only upward-compatible, so an _m0 binary runs on any core but an _m4
binary requires M4/M7.
"""

import argparse
import itertools
import os
import subprocess
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


# ---------------------------------------------------------------------------
# Core–ISA compatibility table
# ---------------------------------------------------------------------------
CORE_MAX_FREQ = {
    "M0": 50,
    "M3": 100,
    "M4": 200,
    "M7": 400,
}

CORE_VOLTAGE = {
    "M0": 0.9,
    "M3": 1.0,
    "M4": 1.0,
    "M7": 1.2,
}

WORKLOAD_CORE_MAP = {
    # Some kernels require FPU — map to compatible cores
    "fir_filter_m4":      ["M4", "M7"],
    "fir_filter_m0":      ["M0", "M3", "M4", "M7"],
    "pid_control_m3":     ["M3", "M4", "M7"],
    "fft_analysis_m0":    ["M0", "M3", "M4", "M7"],
    "fft_analysis_m4":    ["M4", "M7"],
    "aes_encrypt_m4":     ["M4", "M7"],
    "sensor_fusion_m4":   ["M4", "M7"],
    "ble_advertising_m0": ["M0", "M3", "M4", "M7"],
}


# ---------------------------------------------------------------------------
# Single simulation job
# ---------------------------------------------------------------------------

def run_single(config: dict) -> dict:
    """Launch one gem5 SE simulation and return result metadata."""

    core    = config["core"]
    freq    = config["freq"]
    cache   = config["cache"]
    workload = config["workload"]
    gem5_bin = config["gem5_bin"]
    outdir   = config["outdir"]
    cpu_type = config["cpu_type"]
    repo_root = config["repo_root"]

    run_id = f"{core}_f{freq}MHz_c{cache}kB_{workload}"
    # run_dir is passed to gem5 via --outdir, which gem5 resolves relative to
    # its own cwd (repo_root) unless given as an absolute path. Resolve to an
    # absolute path here so results always land in the intended location
    # regardless of what cwd the sweep script itself was launched from.
    run_dir = os.path.abspath(os.path.join(outdir, run_id))
    os.makedirs(run_dir, exist_ok=True)

    cmd = [
        gem5_bin,
        f"--outdir={run_dir}",
        "configs/iot_se.py",
        f"--cpu={core}",
        f"--cpu-type={cpu_type}",
        f"--freq={freq}MHz",
        f"--voltage={CORE_VOLTAGE[core]}",
        f"--cache={cache}kB",
        f"--cmd=workloads/bin/{workload}",
        "--caches",
        "--l2cache",
    ]

    start = time.perf_counter()
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=3600,   # 1-hour hard limit per job
        cwd=repo_root,  # resolves "configs/iot_se.py" and "workloads/bin/..."
                        # relative to the repo root, not whatever directory
                        # the sweep script happened to be launched from
    )
    elapsed = time.perf_counter() - start

    # Persist metadata alongside gem5 stats
    meta = {
        "run_id":    run_id,
        "core":      core,
        "freq_mhz":  freq,
        "cache_kb":  cache,
        "workload":  workload,
        "returncode": result.returncode,
        "wall_time_s": round(elapsed, 2),
        "stats_file": os.path.join(run_dir, "stats.txt"),
    }
    with open(os.path.join(run_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    if result.returncode != 0:
        print(f"[WARN] {run_id} failed (rc={result.returncode})")
        with open(os.path.join(run_dir, "stderr.txt"), "w") as f:
            f.write(result.stderr)

    return meta


# ---------------------------------------------------------------------------
# Sweep builder
# ---------------------------------------------------------------------------

def build_configs(args) -> list:
    configs = []
    for core, freq, cache, workload in itertools.product(
        args.cores, args.freqs, args.caches, args.workloads
    ):
        # Skip frequency / core incompatibilities
        if freq > CORE_MAX_FREQ[core]:
            continue
        # Skip workload / core incompatibilities
        if core not in WORKLOAD_CORE_MAP.get(workload, [core]):
            continue

        configs.append({
            "core":      core,
            "freq":      freq,
            "cache":     cache,
            "workload":  workload,
            "gem5_bin":  args.gem5_bin,
            "outdir":    args.output,
            "cpu_type":  args.cpu_type,
            "repo_root": args.repo_root,
        })

    return configs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="gem5 IoT parameter sweep")
    p.add_argument("--gem5-bin", default="gem5.opt")
    p.add_argument("--repo-root", default=".",
                   help="Directory containing configs/iot_se.py and "
                        "workloads/bin/ - gem5 is launched with this as "
                        "its cwd so the config script's relative paths "
                        "resolve correctly regardless of where this "
                        "sweep script itself is invoked from")
    p.add_argument("--cpu-type", default="MinorCPU",
                   choices=["TimingSimpleCPU", "MinorCPU"],
                   help="gem5 CPU timing model. MinorCPU (in-order "
                        "pipelined) is the default, matching its use as "
                        "the DSE default in the paper's CPU-model "
                        "comparison results.")
    p.add_argument("--cores",     nargs="+", default=["M0", "M3", "M4", "M7"])
    p.add_argument("--freqs",     nargs="+", type=int,
                   default=[10, 50, 100, 200])
    p.add_argument("--caches",    nargs="+", type=int, default=[4, 16, 64])
    p.add_argument("--workloads", nargs="+",
                   default=list(WORKLOAD_CORE_MAP.keys()))
    p.add_argument("--output",    default="results/sweep_output")
    p.add_argument("--jobs", "-j", type=int, default=4,
                   help="Parallel simulation jobs")
    p.add_argument("--dry-run", action="store_true",
                   help="Print commands without executing")
    return p.parse_args()


def main():
    args = parse_args()

    # Resolve these to absolute paths now, while cwd is still the directory
    # the script was launched from. run_single() later launches gem5 with
    # cwd=repo_root, so any relative gem5-bin/output path given on the
    # command line would otherwise be silently reinterpreted relative to
    # repo_root instead of the launch directory, causing
    # "No such file or directory" even when the path was correct as typed.
    args.gem5_bin = os.path.abspath(args.gem5_bin)
    args.output = os.path.abspath(args.output)
    args.repo_root = os.path.abspath(args.repo_root)

    os.makedirs(args.output, exist_ok=True)

    configs = build_configs(args)
    total = len(configs)
    print(f"[sweep] {total} configurations planned across "
          f"{len(args.cores)} cores × {len(args.freqs)} freqs × "
          f"{len(args.caches)} caches × {len(args.workloads)} workloads")
    print(f"[sweep] cpu-type={args.cpu_type}  repo-root={os.path.abspath(args.repo_root)}")

    if args.dry_run:
        for c in configs:
            print(f"  {c['core']} @{c['freq']}MHz cache={c['cache']}kB "
                  f"wl={c['workload']}")
        return

    completed = 0
    failed    = 0

    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(run_single, cfg): cfg for cfg in configs}
        for fut in as_completed(futures):
            try:
                meta = fut.result()
                completed += 1
                status = "OK" if meta["returncode"] == 0 else "FAIL"
                print(f"[{completed}/{total}] {meta['run_id']} "
                      f"{status} ({meta['wall_time_s']:.1f}s)")
                if meta["returncode"] != 0:
                    failed += 1
            except Exception as exc:
                failed += 1
                cfg = futures[fut]
                print(f"[ERROR] {cfg} raised: {exc}")

    print(f"\n[sweep] Done. {completed - failed}/{total} succeeded. "
          f"{failed} failed.")
    print(f"[sweep] Results in: {args.output}")


if __name__ == "__main__":
    main()