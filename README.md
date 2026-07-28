# Gem5-ML: A gem5-Based Framework for Analyzing IoT Microcontrollers with Peripherals and Firmware

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![gem5 v23.1.0.0](https://img.shields.io/badge/gem5-v23.1.0.0-green.svg)](https://www.gem5.org/)

---

## Overview

**Gem5-ML** is a machine learning-enhanced simulation framework for IoT-class ARM Cortex-M microcontrollers. It extends gem5 with IoT-specific peripheral models, representative firmware workload kernels, ML-based surrogate models for design-space exploration (DSE), and microarchitectural anomaly detection.

Cycle fidelity in this framework is **model-dependent**: MinorCPU (in-order pipeline, used for the full 246-configuration sweep) is cycle-accurate for the M0/M3 pipeline depth only; TimingSimpleCPU (used for the single-point comparison in the paper's Table 12) is cycle-approximate. Neither is a validated replica of a specific Cortex-M silicon implementation.

### Key Results

All numbers below are drawn from the real 246-configuration gem5 sweep described in the paper (Section 4, Table 9).

| Metric | Value | Notes |
|--------|-------|-------|
| DSE Speedup (vs. exhaustive) | **2.46×** | At a matched sampling budget of 100 of 246 configurations ($N_{sub}=100$). Speedup is a function of budget alone (identical for random and ML-guided sampling). |
| Pareto Front Coverage | **95.0% (ML-enhanced)** vs. **80.0% (random)** | At the same $N_{sub}=100$ budget, mean over 10 seeds. ML-guided sampling outperforms random sampling by 8–20 percentage points at *every* budget tested. |
| CPI (Performance) Prediction Error | **≤ 0.04% MAE** | Tree-based models and Ensemble, single deterministic 80/20 split (197/49 samples). |
| Energy Prediction Error | **~2–3% MAE** | Best-performing tree-based/ensemble models. |
| Anomaly Detection AUC-ROC | **0.70–0.94** | Score retains ranking ability, but recall at the current calibrated threshold is low (0.00–0.17). Reported directly rather than masked. |
| Hardware validation (Zybo Cortex-A9) | **+24.2% mean overestimation** | gem5 MinorCPU vs. measured silicon across FIR/FFT/PID/AES-128, 10 runs each. |

> **⚠️ Known repository issue.** `scripts/generate_results.py` and `analysis/generate_all_figures.py` currently hardcode an earlier, retracted set of results (10× speedup, 93% Pareto coverage, 2.8%/3.2% prediction error). These scripts have **not yet been updated** to reflect the corrected numbers above and should not be run to regenerate `results/*.csv` or `results/figures/*` until fixed. The real, corrected model-performance numbers live in `ml/ml_performance.csv`; the corresponding file under `results/` is stale. See the paper's Section 5.3, Table 14, and Figure 5 for the full corrected derivation.

---

## Repository Structure

````text
IoT-Aware-Gem5-ML/
├── configs/
│   └── iot_se.py                  # Main IoT SE-mode gem5 configuration
├── workloads/                      # Bare-metal IoT kernel implementations (C)
│   ├── fir_filter.c
│   ├── pid_control.c
│   ├── fft_analysis.c
│   ├── aes_encrypt.c
│   ├── ble_advertising.c
│   ├── sensor_fusion.c
│   ├── startup.s                   # _start entry point / minimal runtime stub
│   ├── Makefile
│   └── bin/                        # Pre-built ISA-suffixed binaries (_m0/_m3/_m4)
├── peripherals/
│   └── iot_peripherals.py          # Memory-mapped ADC/GPIO/UART/SPI/I2C/Timer stubs (IsaFake-based)
├── scripts/
│   ├── run_sweeps.py                # Automated parameter sweep launcher
│   ├── extract_features.py          # gem5 stats.txt → ML feature vectors
│   ├── generate_results.py          # ⚠️ contains retracted/fabricated numbers — do not run (see note above)
│   └── submit_jobs.sh               # SLURM template (illustrative only — not used to produce paper results)
├── ml/
│   ├── surrogate_models.py          # Performance & energy surrogate models
│   ├── anomaly_detection.py         # Microarchitectural anomaly detection
│   ├── energy_model.py              # Component-wise energy decomposition
│   ├── optimization.py              # Multi-objective Pareto optimization
│   └── ml_performance.csv           # Real corrected model-accuracy results (matches paper Table 15)
├── analysis/
│   └── generate_all_figures.py     # ⚠️ still plots retracted numbers — needs updating before use
├── results/
│   ├── MinorCPU/                    # Raw gem5 output, MinorCPU single-point comparison (paper Table 12)
│   │   └── Version 1/2/3/...
│   ├── TimingCPU/                   # Raw gem5 output, TimingSimpleCPU single-point comparison (paper Table 12)
│   │   └── Version 1/2/3/...
│   ├── results/sweep_output/        # Raw gem5 output for the real 246-configuration ground-truth sweep
│   ├── figures/                     # Rendered figures (fig2–fig6 + robustness); currently stale — see warning above
│   ├── temp/                        # Scratch/debug output — safe to delete, should be .gitignore'd
│   ├── dse_results.csv
│   ├── ml_performance.csv           # ⚠️ stale/fabricated — superseded by ml/ml_performance.csv
│   ├── anomaly_results.csv
│   ├── robustness_results.csv
│   └── features.csv                 # Extracted ML feature vectors from the real sweep
├── notebooks/
│   └── full_analysis.ipynb         # End-to-end reproducible notebook
├── docs/
│   └── framework_architecture.md
├── requirements.txt
├── LICENSE
└── README.md
````

> `scripts/submit_jobs.sh` is an optional template for readers deploying this framework on their own HPC/SLURM cluster. **It was not the mechanism used to produce the results in the paper** — all reported results were generated on a single local Linux workstation (see [Build Notes & Reproducibility](#build-notes--reproducibility)).

---

## Installation

### Prerequisites

- gem5 **v23.1.0.0** built with ARM support
- Python 3.8+ (`pip install -r requirements.txt`)
- ARM cross-compiler: `arm-none-eabi-gcc`

### gem5 Build (ARM)

````bash
git clone https://github.com/gem5/gem5.git
cd gem5
git checkout v23.1.0.0
scons build/ARM/gem5.opt -j$(nproc)
````

### Cross-Compiling the Workload Kernels

The bare-metal kernels in `workloads/` are compiled `-nostdlib -ffreestanding` and linked against `workloads/startup.s`, which provides the `_start` entry point:

````asm
    .syntax unified
    .thumb
    .global _start
    .type _start, %function
_start:
    bl main
_hang:
    b _hang
    .size _start, . - _start
````

Build commands (see `workloads/Makefile` for the full set):

````bash
mkdir -p workloads/bin

arm-none-eabi-gcc -O2 -mcpu=cortex-m4 -mthumb -nostdlib -ffreestanding \
  -o workloads/bin/fir_filter_m4 workloads/startup.s workloads/fir_filter.c -lgcc

arm-none-eabi-gcc -O2 -mcpu=cortex-m0 -mthumb -nostdlib -ffreestanding \
  -o workloads/bin/fft_analysis_m0 workloads/startup.s workloads/fft_analysis.c -lgcc

arm-none-eabi-gcc -O2 -mcpu=cortex-m3 -mthumb -nostdlib -ffreestanding \
  -o workloads/bin/pid_control_m3 workloads/startup.s workloads/pid_control.c -lgcc

arm-none-eabi-gcc -O2 -mcpu=cortex-m4 -mthumb -nostdlib -ffreestanding \
  -o workloads/bin/aes_encrypt_m4 workloads/startup.s workloads/aes_encrypt.c -lgcc -lc -lnosys

arm-none-eabi-gcc -O2 -mcpu=cortex-m0 -mthumb -nostdlib -ffreestanding \
  -o workloads/bin/ble_advertising_m0 workloads/startup.s workloads/ble_advertising.c -lgcc -lc -lnosys

arm-none-eabi-gcc -O2 -mcpu=cortex-m4 -mfpu=fpv4-sp-d16 -mfloat-abi=hard \
  -mthumb -nostdlib -ffreestanding \
  -o workloads/bin/sensor_fusion_m4 workloads/startup.s workloads/sensor_fusion.c -lgcc -lc -lnosys
````

- `-lgcc` is required on every target for the soft-float helper routines used by floating-point kernels.
- `-lc -lnosys` is additionally required on kernels calling `memcpy`/`memset` (`aes_encrypt`, `ble_advertising`, `sensor_fusion`).
- Omitting `startup.s` will crash gem5 with `panic: Attempted to execute unknown instruction` after `main()` returns.

---

## Quick Start

### 1. Run a Single Workload

````bash
build/ARM/gem5.opt configs/iot_se.py \
  --cpu-type MinorCPU \
  --cmd workloads/bin/fir_filter_m4 \
  --l1d_size=16kB --l1i_size=16kB --l2_size=64kB
````

`--cpu-type` accepts `TimingSimpleCPU` or `MinorCPU`. **MinorCPU is the model used for the real 246-configuration sweep; TimingSimpleCPU is used only for the single-point CPU-model comparison (paper Table 12).**

### 2. Automated Design Space Sweep

````bash
python scripts/run_sweeps.py \
  --cores M0 M3 M4 M7 \
  --freqs 10 50 100 200 \
  --caches 4 16 64 \
  --output results/results/sweep_output/
````

Raw per-configuration gem5 output (`config.ini`, `config.json`, `stats.txt`) is written under `results/results/sweep_output/`, matching what's already checked into this repo from the original run.

### 3. Extract ML Features

````bash
python scripts/extract_features.py \
  --stats-dir results/results/sweep_output/ \
  --output results/features.csv
````

### 4. Train Surrogate Models

````bash
python ml/surrogate_models.py \
  --features results/features.csv \
  --output ml/ml_performance.csv
````

### 5. Run Anomaly Detection

````bash
python ml/anomaly_detection.py \
  --features results/features.csv \
  --output results/anomaly_results.csv
````

### 6. Generate Figures

````bash
python analysis/generate_all_figures.py
````

> **Do not rely on this yet** — as noted above, this script currently plots hardcoded, retracted numbers rather than reading from `ml/ml_performance.csv` or the real sweep output. It needs to be updated to consume the actual CSVs before its output can be trusted.

---

## Design Space Parameters

The framework explores **14 design parameters** spanning processor, memory, peripheral, and workload domains (matching paper Table 11):

| Category | Parameter | Range |
|----------|-----------|-------|
| Processor | Core type | M0, M3, M4, M7 |
| Processor | Clock frequency | 1–200 MHz |
| Processor | Voltage | 0.8–1.2 V |
| Memory | Cache size | 4–64 KB |
| Memory | SRAM size | 32–256 KB |
| Memory | Flash size | 128–1024 KB |
| Peripherals | ADC resolution | 8–12 bits |
| Peripherals | Interfaces | SPI, I2C, UART |
| Peripherals | Bus architecture | AHB-only / AHB+APB |
| Peripherals | Power-gating mode | Always-on / Peripheral gating |
| Peripherals | Security feature | TrustZone disabled / enabled |
| Workload | Input data rate | 1–1000 samples/s |
| Workload | Processing complexity | Low, Medium, High |
| Workload | Communication interval | 1–60 minutes |

**Processing complexity is defined operationally:** *Low* = single-kernel execution with no peripheral activity; *Medium* = one kernel plus one active peripheral; *High* = concurrent multi-kernel execution with two or more peripherals and inter-kernel communication.

The **real 246-configuration sweep** checked into `results/results/sweep_output/` varies core type, clock frequency, and cache size only (voltage held fixed per core); it does not exhaustively sweep all 14 parameters simultaneously. Extending to the full 14-parameter space is future work (paper Section 5.5.1).

---

## Peripheral Models

All peripherals (ADC, GPIO, UART, SPI, I2C, Timer) are implemented in `peripherals/iot_peripherals.py` as gem5 `IsaFake` memory-mapped stub devices: fixed address/latency, no register-level behavior, DMA, interrupt priorities, or clock-domain crossing modeling. This is a functional stub sufficient for measuring CPU-side access-latency effects, not a behavioral peripheral model — see paper Section 3.2.4 and the Limitations (Section 6.2) for the full disclosure.

---

## Build Notes & Reproducibility

`configs/iot_se.py` targets gem5 v23.1.0.0 directly. If building against a different release, the following gem5-version-dependent fixes may be needed, in the order they surface:

1. **`AttributeError: Class BasicPioDevice has no parameter pio_size`** — remove `pio_size=...`; the PIO address-range size is fixed internally in v23.1.0.
2. **`Error setting param BasicPioDevice.pio_latency`** — `pio_latency` is `Latency`-typed; pass a time-string (`"20ns"`), not a bare int.
3. **`fatal: Cannot instantiate an abstract SimObject`** — `BasicPioDevice` is abstract in v23.1.0; use `IsaFake` instead:
````python
   system.adc = IsaFake(pio_addr=0x10010000, pio_size=0x10, pio_latency="20ns")
   system.membus.mem_side_ports = system.adc.pio
````
4. **`fatal condition !seWorkload occurred`** — explicitly set `system.workload = SEWorkload.init_compatible(args.cmd)` before creating the `Process`.
5. **`panic: Attempted to execute unknown instruction`** after the workload completes — link `workloads/startup.s` into every binary.
6. **Bounding simulation length** — since binaries hang in an infinite loop rather than issuing an exit syscall, bound simulations from the gem5 side:
````python
   parser.add_argument("--maxinsts", type=int, default=50_000_000)
   system.cpu.max_insts_any_thread = args.maxinsts
````

### Full Reproducibility Specification

| Component | Value |
|---|---|
| gem5 | v23.1.0.0, `build/ARM/gem5.opt` (commit not recorded) |
| Cross-compiler | `arm-none-eabi-gcc`, flags as listed above |
| ML pipeline | Python 3.12.3, scikit-learn 1.8.0, NumPy 2.4.4, pandas 3.0.2 |
| Random seeds | 42 (sklearn / feature extraction / autoencoder), 77 (fault-injection RNG) |
| Train/test split | Performance: 80/20, non-stratified (197/49); Anomaly: 70/30 (172/74) |
| Cross-validation | Not performed in this version (single deterministic split only) |
| Simulation host | Single Linux workstation (**not** an HPC/SLURM cluster); 246 configs, ≈6.05 hrs total compute |

This matches Table 9 of the paper.

---

## Supported Workload Kernels

| Kernel | Category | Complexity | In the real 246-config sweep? |
|--------|----------|------------|:---:|
| FIR Filter (8-tap) | Sensing | O(n) | ✅ |
| PID Controller | Control | O(1) | ✅ |
| FFT (64-point) | Processing | O(n log n) | ✅ |
| AES-128 Encryption | Security | O(1) | ✅ |
| BLE Advertising | Communication | O(1) | ✅ |
| Kalman Filter Fusion | Sensing | O(k³) | ✅ |

---

## Testing on Zybo Zynq 7000

Step 1 — boot the board:

````bash
sudo minicom -b 115200 -D /dev/ttyUSB1 -o
````

The paper's Section 5.7 hardware validation (measured +24.2% mean gem5-vs-silicon overestimation, FIPS-197 AES correctness check) was performed on this board. See paper Table 19/20b for the full hardware/software configuration and per-kernel results.

---

## Funding

This work is part of the **SCAMA** (Secure-by-Design Computing Against Microarchitectural Attacks) project (ANR-23-CE39-0011), funded by the French National Research Agency (ANR).

---

## License

MIT License. See [LICENSE](LICENSE) for details.