#!/usr/bin/env python3
"""
scripts/extract_features.py
Parse gem5 stats.txt files from sweep output directories and assemble a
feature matrix CSV suitable for ML model training.

Extracted feature categories (Table 5 of the paper):
  - Performance counters: CPI, instruction count, branch mispredictions,
    L1 I/D cache hit/miss rates
  - Power metrics: dynamic/leakage/static/IO power (modelled analytically)
  - Timing behavior: simulated ticks as proxy for interrupt latency
  - Resource utilization: memory bandwidth, stall cycles, bus contention

Usage:
    python scripts/extract_features.py \
        --stats-dir results/sweep_output/ \
        --output    results/features.csv
"""

import argparse
import json
import os
import re
import csv
import math
import numpy as np
from pathlib import Path


# ---------------------------------------------------------------------------
# gem5 stats key patterns
# ---------------------------------------------------------------------------

STAT_PATTERNS = {
    # Performance counters
    "sim_ticks":          r"^sim_ticks\s+([\d.e+]+)",
    "sim_insts":          r"^sim_insts\s+([\d.e+]+)",
    "cpi":                r"^system\.cpu\.cpi\s+([\d.e+]+)",
    "ipc":                r"^system\.cpu\.ipc\s+([\d.e+]+)",
    "branch_misses":      r"^system\.cpu\.branchPred\.condIncorrect\s+([\d.e+]+)",
    # L1 I-cache
    "l1i_hits":           r"^system\.cpu\.icache\.hits\s+([\d.e+]+)",
    "l1i_misses":         r"^system\.cpu\.icache\.misses\s+([\d.e+]+)",
    # L1 D-cache
    "l1d_hits":           r"^system\.cpu\.dcache\.hits\s+([\d.e+]+)",
    "l1d_misses":         r"^system\.cpu\.dcache\.misses\s+([\d.e+]+)",
    # L2 cache
    "l2_hits":            r"^system\.l2cache\.hits\s+([\d.e+]+)",
    "l2_misses":          r"^system\.l2cache\.misses\s+([\d.e+]+)",
    # Memory bandwidth
    "mem_reads":          r"^system\.mem_ctrl\.readReqs\s+([\d.e+]+)",
    "mem_writes":         r"^system\.mem_ctrl\.writeReqs\s+([\d.e+]+)",
    # Stall cycles
    "stall_cycles":       r"^system\.cpu\.idleCycles\s+([\d.e+]+)",
    # Bus transactions
    "bus_transactions":   r"^system\.membus\.transDist::total\s+([\d.e+]+)",
}


def parse_stats_file(stats_path: str) -> dict:
    """Extract scalar statistics from a gem5 stats.txt file."""
    stats = {k: 0.0 for k in STAT_PATTERNS}
    if not os.path.exists(stats_path):
        return stats

    with open(stats_path, "r", errors="replace") as f:
        content = f.read()

    for key, pattern in STAT_PATTERNS.items():
        m = re.search(pattern, content, re.MULTILINE)
        if m:
            try:
                stats[key] = float(m.group(1))
            except ValueError:
                stats[key] = 0.0

    return stats


def derive_features(raw: dict, meta: dict) -> dict:
    """Compute derived features from raw gem5 stats and config metadata."""
    feat = {}

    # --- Config metadata ---
    core_enc = {"M0": 0, "M3": 1, "M4": 2, "M7": 3}
    feat["core_id"]    = core_enc.get(meta.get("core", "M4"), 2)
    feat["freq_mhz"]   = float(meta.get("freq_mhz", 100))
    feat["cache_kb"]   = float(meta.get("cache_kb", 16))
    feat["voltage"]    = float(meta.get("voltage", 1.0))

    # --- Performance counters ---
    sim_ticks = max(raw["sim_ticks"], 1.0)
    sim_insts = max(raw["sim_insts"], 1.0)

    feat["cpi"]        = raw["cpi"] if raw["cpi"] > 0 else sim_ticks / sim_insts
    feat["ipc"]        = 1.0 / feat["cpi"] if feat["cpi"] > 0 else 0.0
    feat["sim_insts"]  = sim_insts

    # --- Cache miss rates ---
    l1i_total = raw["l1i_hits"] + raw["l1i_misses"]
    l1d_total = raw["l1d_hits"] + raw["l1d_misses"]
    l2_total  = raw["l2_hits"]  + raw["l2_misses"]

    feat["l1i_miss_rate"] = raw["l1i_misses"] / max(l1i_total, 1)
    feat["l1d_miss_rate"] = raw["l1d_misses"] / max(l1d_total, 1)
    feat["l2_miss_rate"]  = raw["l2_misses"]  / max(l2_total,  1)
    feat["l1i_hit_rate"]  = 1.0 - feat["l1i_miss_rate"]
    feat["l1d_hit_rate"]  = 1.0 - feat["l1d_miss_rate"]

    # --- Branch behavior ---
    feat["branch_misses"]     = raw["branch_misses"]
    feat["branch_miss_rate"]  = raw["branch_misses"] / max(sim_insts, 1)

    # --- Memory bandwidth ---
    feat["mem_reads"]    = raw["mem_reads"]
    feat["mem_writes"]   = raw["mem_writes"]
    feat["mem_bandwidth"] = (raw["mem_reads"] + raw["mem_writes"]) / (sim_ticks * 1e-9 + 1e-12)

    # --- Stalls and bus ---
    feat["stall_ratio"]      = raw["stall_cycles"] / max(sim_ticks, 1)
    feat["bus_transactions"] = raw["bus_transactions"]

    # --- Analytical energy model (Equations 3–4) ---
    # Parameters fitted to ARM Cortex-M characterization data
    alpha  = 0.15    # activity factor
    C      = 5e-12   # load capacitance (F)
    V      = feat["voltage"]
    F      = feat["freq_mhz"] * 1e6
    t_exec = sim_ticks / (F + 1e-12)  # execution time in seconds

    # Dynamic power: P_dyn = alpha * C * V^2 * F (Equation 4)
    P_dynamic = alpha * C * (V ** 2) * F * (1.0 - feat["stall_ratio"])
    E_dynamic = P_dynamic * t_exec

    # Leakage (temperature-independent approximation)
    I_leak = {"M0": 1e-6, "M3": 5e-6, "M4": 10e-6, "M7": 50e-6}
    P_leak = I_leak.get(meta.get("core", "M4"), 10e-6) * V
    E_leak = P_leak * t_exec

    # Static / idle power
    P_static = 0.1 * P_dynamic
    E_static = P_static * t_exec

    # I/O power (proportional to bus activity)
    P_io = raw["bus_transactions"] * 1e-10 * V
    E_io = P_io * t_exec

    feat["power_dynamic_mw"]  = P_dynamic  * 1e3
    feat["power_leakage_uw"]  = P_leak     * 1e6
    feat["power_static_mw"]   = P_static   * 1e3
    feat["power_io_uw"]       = P_io       * 1e6
    feat["energy_total_nj"]   = (E_dynamic + E_leak + E_static + E_io) * 1e9

    # Workload label encoding
    wl_map = {
        "fir_filter_m4": 0, "fir_filter_m0": 0,
        "pid_control_m3": 1,
        "fft_analysis_m4": 2, "fft_analysis_m0": 2,
        "aes_encrypt_m4": 3,
        "ble_advertising_m0": 4,
        "sensor_fusion_m4": 5,
    }
    feat["workload_id"] = wl_map.get(meta.get("workload", ""), -1)
    feat["run_id"]      = meta.get("run_id", "unknown")

    return feat


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Extract ML features from gem5 sweeps")
    p.add_argument("--stats-dir", required=True,
                   help="Directory containing per-run subdirectories")
    p.add_argument("--output",    default="results/features.csv")
    return p.parse_args()


def main():
    args = parse_args()
    stats_dir = Path(args.stats_dir)

    all_features = []
    run_dirs = sorted([d for d in stats_dir.iterdir() if d.is_dir()])
    print(f"[extract] Found {len(run_dirs)} run directories in {stats_dir}")

    for run_dir in run_dirs:
        stats_file = run_dir / "stats.txt"
        meta_file  = run_dir / "meta.json"

        if not meta_file.exists():
            continue

        with open(meta_file) as f:
            meta = json.load(f)

        raw  = parse_stats_file(str(stats_file))
        feat = derive_features(raw, meta)
        all_features.append(feat)

    if not all_features:
        print("[extract] No features extracted. Check stats-dir path.")
        return

    # Write CSV
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    fieldnames = list(all_features[0].keys())
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_features)

    print(f"[extract] Wrote {len(all_features)} rows × {len(fieldnames)} features "
          f"to {args.output}")


if __name__ == "__main__":
    main()
