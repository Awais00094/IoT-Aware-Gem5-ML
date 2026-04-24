# Gem5-ML Framework Architecture

## Overview

The Gem5-ML framework is structured as four tightly coupled layers that span
from raw workload execution to design-space insight generation (Figure 1,
Section 3.1).

```
┌─────────────────────────────────────────────────────────────────┐
│                      IoT Workloads                              │
│   FIR │ PID │ FFT │ AES │ BLE │ Sensor Fusion │ LZ77           │
└───────────────────────────┬─────────────────────────────────────┘
                            │ cross-compiled ARM binaries
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│              Enhanced gem5 Simulation Core                      │
│                                                                 │
│  ┌─────────────┐  ┌──────────────┐  ┌──────────────────────┐  │
│  │ Cortex-M     │  │ Memory       │  │ IoT Peripherals      │  │
│  │ M0/M3/M4/M7  │  │ L1-I/D+L2   │  │ ADC │ GPIO │ UART    │  │
│  │ 1-400 MHz    │  │ SRAM + Flash │  │ SPI │ I2C  │ Timer   │  │
│  └─────────────┘  └──────────────┘  └──────────────────────┘  │
│                                                                 │
│  SE Mode  ──►  stats.txt  (CPI, cache rates, power, latency)   │
└───────────────────────────┬─────────────────────────────────────┘
                            │ scripts/extract_features.py
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│             Workload Characterisation Engine                    │
│                                                                 │
│  Feature vector (Table 5):                                      │
│    Performance: CPI, IPC, branch miss rate, cache miss rates    │
│    Power:       dynamic, leakage, static, I/O power (Eq. 3-4)  │
│    Timing:      interrupt latency, peripheral access times       │
│    Resources:   stall ratio, memory bandwidth, bus contention   │
└───────────────────────────┬─────────────────────────────────────┘
                            │ results/features.csv
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│              Machine Learning Analytics Layer                   │
│                                                                 │
│  Surrogate Models (ml/surrogate_models.py):                     │
│    Linear Reg │ Decision Tree │ Random Forest                   │
│    Gradient Boosting │ Neural Network │ Ensemble (Table 9)      │
│    Eq. 2: ŷ_perf = Σ w_i f_i(x)                               │
│                                                                 │
│  Energy Model (ml/energy_model.py):                             │
│    Eq. 3: E_total = E_dyn + E_leak + E_static + E_io            │
│    Eq. 4: E_dyn  = α·C·V²·f_switch + I_short·V·t_switch        │
│                                                                 │
│  Anomaly Detection (ml/anomaly_detection.py):                   │
│    Algorithm 1: s_t = α·ε_t + β·d_t   (combined score)        │
│    ε_t = autoencoder reconstruction error                       │
│    d_t = Mahalanobis distance                                   │
│    Detects: Interrupt Storm, Cache Thrashing, Memory Leak,      │
│             Voltage Droop, Timing Violation, Security Breach    │
│                                                                 │
│  Optimization (ml/optimization.py):                             │
│    Eq. 5: min F(x) = [f_power(x), -f_perf(x), f_cost(x)]      │
│    Strategies: Pareto extraction, Bayesian BO, NSGA-II GA       │
└───────────────────────────┬─────────────────────────────────────┘
                            │ results/{ml_performance,anomaly_results}.csv
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│             Visualisation & Reporting Interface                 │
│                                                                 │
│  analysis/generate_all_figures.py                               │
│    Fig 2: DSE efficiency  (Table 8)                             │
│    Fig 3: ML accuracy     (Table 9)                             │
│    Fig 4: Energy breakdown                                      │
│    Fig 5: Anomaly detection scatter                             │
│    Fig 6: Scalability     (linear vs exponential)              │
└─────────────────────────────────────────────────────────────────┘
```

---

## Data Flow: One Simulation Run

```
gem5.opt configs/iot_se.py              # launch simulation
    └── ARM Cortex-M4 @ 100 MHz        # CPU model
    └── L1 16 kB / L2 64 kB            # memory hierarchy
    └── ADC + GPIO + UART (mmapped)    # peripherals
    └── workloads/bin/fir_filter_m4    # cross-compiled kernel
           │
           ▼
    m5out/stats.txt                    # raw gem5 statistics
           │
    scripts/extract_features.py
           │
           ▼
    results/features.csv               # one row per config
    [core_id, freq_mhz, cache_kb, voltage,
     l1d_miss_rate, l1i_miss_rate, l2_miss_rate,
     branch_miss_rate, stall_ratio, mem_bandwidth,
     bus_transactions, workload_id,
     cpi, energy_total_nj, power_dynamic_mw, ...]
           │
    ml/surrogate_models.py
           │
           ▼
    results/ml_performance.csv         # model accuracy table
    results/anomaly_results.csv        # detection metrics
           │
    analysis/generate_all_figures.py
           │
           ▼
    results/figures/fig{2-6}_*.pdf
```

---

## Key Equations

| Equation | Description | File |
|----------|-------------|------|
| Eq. 1 | Cache access time model: `T = T_lookup + H·T_hit + (1-H)·T_miss` | Section 3.2.3 |
| Eq. 2 | Ensemble prediction: `ŷ_perf = Σ w_i·f_i(x)` | `ml/surrogate_models.py` |
| Eq. 3 | Total energy: `E_total = E_dyn + E_leak + E_static + E_io` | `ml/energy_model.py` |
| Eq. 4 | Dynamic energy: `E_dyn = α·C·V²·f_sw + I_sc·V·t_sw` | `ml/energy_model.py` |
| Eq. 5 | Multi-objective optimisation (Pareto) | `ml/optimization.py` |
| Alg. 1 | Anomaly score: `s_t = α·ε_t + β·d_t`, alert if `s_t > τ` | `ml/anomaly_detection.py` |

---

## Processor Configurations (Table 2)

| Core    | ISA      | Max Freq | Power Profile | Special Features |
|---------|----------|----------|---------------|-----------------|
| M0      | ARMv6-M  | 50 MHz   | Ultra-low     | Basic DSP       |
| M3      | ARMv7-M  | 100 MHz  | Low           | Enhanced DSP    |
| M4      | ARMv7E-M | 200 MHz  | Balanced      | FPU, SIMD       |
| M7      | ARMv7E-M | 400 MHz  | High perf.    | Cache, TCM      |

---

## Peripheral Latency Models (Table 3)

| Peripheral | Interface | Power         | Latency Model          |
|------------|-----------|---------------|------------------------|
| ADC        | Mmapped   | 0.1–1 mW      | Sampling + conversion  |
| GPIO       | Mmapped   | 0.01 mW/pin   | Immediate (~1 ns)      |
| SPI        | Mmapped   | 0.5–2 mW      | 8/f_SPI + setup        |
| I2C        | Mmapped   | 0.3–1 mW      | 9 clocks + stretch     |
| UART       | Mmapped   | 0.2–1 mW      | 10 bit-periods/byte    |
| Timer      | Mmapped   | 0.05 mW       | Prescaler-dependent    |
