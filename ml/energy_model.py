#!/usr/bin/env python3
"""
ml/energy_model.py
Component-wise energy decomposition model (Equations 3–4).

Models total energy as:
    E_total = E_dynamic + E_leakage + E_static + E_io

Dynamic energy (Eq. 4):
    E_dyn = alpha * C * V_dd^2 * f_switch + I_short * V_dd * t_switch

Provides per-workload power breakdowns matching Figure 4b of the paper.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict


# ---------------------------------------------------------------------------
# ARM Cortex-M power parameters (fitted to published characterization data)
# ---------------------------------------------------------------------------

@dataclass
class CortexMPowerParams:
    """Technology parameters for a given Cortex-M variant."""
    core:        str
    # Dynamic
    alpha:       float   # activity factor
    C_load_pF:   float   # effective load capacitance (pF)
    I_short_uA:  float   # short-circuit current (µA)
    # Leakage
    I_leak_uA:   float   # leakage current at nominal V, 25 °C
    # Supply
    V_nom:       float   # nominal supply voltage (V)
    V_min:       float   # minimum supply (V)
    V_max:       float   # maximum supply (V)
    # Thermal (simplified)
    theta_ja:    float = 50.0   # junction-to-ambient (°C/W)


CORE_PARAMS: Dict[str, CortexMPowerParams] = {
    "M0": CortexMPowerParams("M0",  alpha=0.10, C_load_pF=2.5,  I_short_uA=0.5,
                              I_leak_uA=1.0,   V_nom=0.9, V_min=0.8, V_max=1.2),
    "M3": CortexMPowerParams("M3",  alpha=0.12, C_load_pF=4.5,  I_short_uA=1.0,
                              I_leak_uA=5.0,   V_nom=1.0, V_min=0.8, V_max=1.2),
    "M4": CortexMPowerParams("M4",  alpha=0.15, C_load_pF=6.5,  I_short_uA=2.0,
                              I_leak_uA=10.0,  V_nom=1.0, V_min=0.8, V_max=1.2),
    "M7": CortexMPowerParams("M7",  alpha=0.20, C_load_pF=12.0, I_short_uA=5.0,
                              I_leak_uA=50.0,  V_nom=1.2, V_min=0.9, V_max=1.2),
}


# ---------------------------------------------------------------------------
# Energy decomposition functions
# ---------------------------------------------------------------------------

def dynamic_power_mw(params: CortexMPowerParams, Vdd: float,
                     freq_mhz: float, activity_factor: float = 1.0) -> float:
    """
    P_dynamic = alpha * C * V_dd^2 * f  (switching component)
    Returns power in mW.
    """
    C = params.C_load_pF * 1e-12   # F
    f = freq_mhz * 1e6             # Hz
    p_sw = params.alpha * activity_factor * C * (Vdd ** 2) * f
    # Short-circuit component (typically ~10% of dynamic)
    t_switch = 1.0 / f             # approximate switch time = 1 period
    p_sc = params.I_short_uA * 1e-6 * Vdd  # I_short * Vdd
    return (p_sw + p_sc) * 1e3    # W → mW


def leakage_power_uw(params: CortexMPowerParams, Vdd: float,
                     temp_c: float = 25.0) -> float:
    """
    P_leakage = I_leak * V_dd * exp(k_T * (T - T_ref))
    Simplified exponential temperature dependence.
    Returns power in µW.
    """
    k_T    = 0.08    # temperature coefficient (1/°C, simplified)
    T_ref  = 25.0
    I_leak = params.I_leak_uA * 1e-6 * np.exp(k_T * (temp_c - T_ref))
    return I_leak * Vdd * 1e6     # W → µW


def static_power_mw(p_dynamic: float, duty_cycle: float = 0.3) -> float:
    """
    Static power = idle fraction * dynamic power (simplified).
    """
    return p_dynamic * (1.0 - duty_cycle) * 0.05


def io_power_uw(bus_transactions: float, Vdd: float) -> float:
    """
    I/O power proportional to bus switch activity.
    Coefficient fitted to measured LoRa/BLE radio active current.
    """
    k_io = 1e-7   # energy per transaction (J)
    return bus_transactions * k_io * Vdd * 1e6   # → µW


def total_energy_nj(params: CortexMPowerParams,
                    Vdd: float, freq_mhz: float,
                    exec_time_us: float, bus_transactions: float,
                    activity_factor: float = 1.0,
                    temp_c: float = 25.0) -> Dict[str, float]:
    """
    Compute full energy breakdown matching Equations 3–4.
    Returns dict of component energies in nJ.
    """
    t_s = exec_time_us * 1e-6   # execution time in seconds

    P_dyn  = dynamic_power_mw(params, Vdd, freq_mhz, activity_factor) * 1e-3
    P_leak = leakage_power_uw(params, Vdd, temp_c) * 1e-6
    P_stat = static_power_mw(P_dyn * 1e3) * 1e-3
    P_io   = io_power_uw(bus_transactions, Vdd) * 1e-6

    E_dyn  = P_dyn  * t_s * 1e9   # → nJ
    E_leak = P_leak * t_s * 1e9
    E_stat = P_stat * t_s * 1e9
    E_io   = P_io   * t_s * 1e9
    E_tot  = E_dyn + E_leak + E_stat + E_io

    return {
        "E_dynamic_nJ":  round(E_dyn,  4),
        "E_leakage_nJ":  round(E_leak, 4),
        "E_static_nJ":   round(E_stat, 4),
        "E_io_nJ":       round(E_io,   4),
        "E_total_nJ":    round(E_tot,  4),
        "P_dynamic_mw":  round(P_dyn  * 1e3, 4),
        "P_leakage_uw":  round(P_leak * 1e6, 4),
    }


# ---------------------------------------------------------------------------
# Workload energy profiles
# ---------------------------------------------------------------------------

WORKLOAD_PROFILES = {
    "FIR Filter": {
        "exec_time_us": 120.0, "bus_transactions": 8500,
        "activity_factor": 0.65, "description": "8-tap FIR, 256 samples × 100 iters"
    },
    "PID Control": {
        "exec_time_us": 5.0,   "bus_transactions": 300,
        "activity_factor": 0.20, "description": "Discrete PID, 10k steps"
    },
    "FFT Analysis": {
        "exec_time_us": 85.0,  "bus_transactions": 6200,
        "activity_factor": 0.70, "description": "64-point FFT × 500 iters"
    },
    "AES Encryption": {
        "exec_time_us": 45.0,  "bus_transactions": 2800,
        "activity_factor": 0.55, "description": "AES-128 ECB, 1000 blocks"
    },
    "BLE Advertising": {
        "exec_time_us": 18.0,  "bus_transactions": 12000,
        "activity_factor": 0.35, "description": "BLE adv. packet construction"
    },
    "Sensor Fusion": {
        "exec_time_us": 220.0, "bus_transactions": 15000,
        "activity_factor": 0.75, "description": "Kalman filter, 6D, 1000 steps"
    },
}


def compute_workload_table(core: str = "M4", Vdd: float = 1.0,
                           freq_mhz: float = 100.0) -> pd.DataFrame:
    """Compute energy table for all workloads on a given core config."""
    params = CORE_PARAMS[core]
    rows = []
    for wl, prof in WORKLOAD_PROFILES.items():
        e = total_energy_nj(
            params, Vdd, freq_mhz,
            exec_time_us=prof["exec_time_us"],
            bus_transactions=prof["bus_transactions"],
            activity_factor=prof["activity_factor"],
        )
        e["Workload"] = wl
        e["Core"]     = core
        e["Freq_MHz"] = freq_mhz
        e["Vdd_V"]    = Vdd
        rows.append(e)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== Component-wise Energy Breakdown (Cortex-M4 @ 100 MHz, 1.0 V) ===\n")
    df = compute_workload_table(core="M4", Vdd=1.0, freq_mhz=100.0)
    cols = ["Workload", "E_dynamic_nJ", "E_leakage_nJ",
            "E_static_nJ", "E_io_nJ", "E_total_nJ"]
    print(df[cols].to_string(index=False))

    print("\n=== Cross-Core Energy Comparison (FIR Filter) ===\n")
    fir_rows = []
    for core, params in CORE_PARAMS.items():
        e = total_energy_nj(
            params, params.V_nom, CORE_MAX_FREQ := {"M0":50,"M3":100,"M4":200,"M7":400}[core],
            exec_time_us=WORKLOAD_PROFILES["FIR Filter"]["exec_time_us"],
            bus_transactions=WORKLOAD_PROFILES["FIR Filter"]["bus_transactions"],
        )
        e["Core"] = core
        fir_rows.append(e)
    df2 = pd.DataFrame(fir_rows)
    print(df2[["Core", "E_dynamic_nJ", "E_leakage_nJ", "E_total_nJ"]].to_string(index=False))
