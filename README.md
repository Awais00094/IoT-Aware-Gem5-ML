# Gem5-ML: A gem5-Based Framework for Analyzing IoT Microcontrollers with Peripherals and Firmware

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![gem5 v23.1.0.0](https://img.shields.io/badge/gem5-v23.1.0.0-green.svg)](https://www.gem5.org/)

<!-- > **Best Paper Award — AISC 2026**  
> Muhammad Awais, Maria Mushtaq, Lirida Naviner, Jawad Haj Yahya, Florent Bruguier, Nicolas Sklavos  
> COMELEC, Télécom Paris, Institut Polytechnique de Paris
 -->
---

## Overview

**Gem5-ML** is a machine learning-enhanced simulation framework for IoT-class ARM Cortex-M microcontrollers. It extends gem5 with IoT-specific peripheral models, representative firmware workload kernels, ML-based surrogate models for design-space exploration (DSE), and microarchitectural anomaly detection.

Cycle fidelity in this framework is **model-dependent**: MinorCPU (in-order pipeline, used for the full 246-configuration sweep) is cycle-accurate for the M0/M3 pipeline depth only; TimingSimpleCPU (used for the single-point comparison in the paper's Table 12) is cycle-approximate. Neither is a validated replica of a specific Cortex-M silicon implementation — see [Build Notes & Reproducibility](#build-notes--reproducibility) and the paper's Section 3.1/Table 5 for the full accuracy classification.

### Key Results

All numbers below are drawn from the real 246-configuration gem5 sweep described in the paper (Section 4, Table 9), not from an idealized or projected estimate.

| Metric | Value | Notes |
|--------|-------|-------|
| DSE Speedup (vs. exhaustive) | **2.46×** | At a matched sampling budget of 100 of 246 configurations ($N_{sub}=100$). Speedup is a function of budget alone (identical for random and ML-guided sampling); see below. |
| Pareto Front Coverage | **95.0% (ML-enhanced)** vs. **80.0% (random)** | At the same $N_{sub}=100$ budget, mean over 10 seeds. ML-guided sampling outperforms random sampling by 8–20 percentage points at *every* budget tested ($N_{sub} \in \{40,60,80,100,120\}$) — this consistent advantage, not any single speedup/coverage pair, is the robust result. |
| CPI (Performance) Prediction Error | **≤ 0.04% MAE** | Tree-based models (Decision Tree, Random Forest, Gradient Boosting) and Ensemble, on a single deterministic 80/20 split (197/49 samples). |
| Energy Prediction Error | **~2–3% MAE** | Best-performing tree-based/ensemble models. |
| Anomaly Detection AUC-ROC | **0.70–0.94** | The underlying score retains meaningful ranking ability, but **recall at the current calibrated threshold is low (0.00–0.17)** — precision is high when the detector fires, but it misses most injected anomalies at this training-set size. Reported directly rather than masked; see the paper's Section 5.4.2. |
| Hardware validation (Zybo Cortex-A9) | **+24.2% mean overestimation** | gem5 MinorCPU vs. measured silicon across FIR/FFT/PID/AES-128, 10 runs each. Bias is systematic and preserves Pareto ranking (Section 5.7.1). |

> **Note on these numbers.** An earlier version of this README (and the corresponding paper draft) reported "10× speedup, 93% Pareto coverage, <3% error, AUC-ROC ≥ 0.89" as a single combined headline. On internal audit, we found that speedup and Pareto coverage trade off directly against the sampling budget, and no budget achieves both a large speedup *and* near-complete coverage simultaneously — so that combined claim did not correspond to any one honestly measured operating point. The table above reports the real, reproducible result instead: a single defensible operating point ($N_{sub}=100$) plus the fact that ML-guided sampling's advantage over random sampling holds at every budget tested. Full derivation: paper Section 5.3, Table 14, Figure 5.

---

## Repository Structure

````text
gem5-ml/
├── configs/                    # gem5 Python configuration scripts
│   ├── iot_se.py               # Main IoT SE-mode config
│   └── example/se.py           # Minimal example config
├── workloads/                  # Bare-metal IoT kernel implementations (C)
│   ├── fir_filter.c
│   ├── pid_control.c
│   ├── fft_analysis.c
│   ├── aes_encrypt.c
│   ├── ble_advertising.c
│   ├── sensor_fusion.c
│   └── Makefile
├── peripherals/                # gem5 memory-mapped peripheral models
│   ├── adc_model.py
│   ├── gpio_model.py
│   ├── uart_model.py
│   ├── spi_model.py
│   ├── i2c_model.py
│   └── timer_model.py
├── scripts/                    # Automation and feature extraction
│   ├── run_sweeps.py           # Automated parameter sweep launcher
│   ├── extract_features.py     # gem5 stats → ML feature vectors
│   └── submit_jobs.sh          # SLURM job submission template (illustrative only — see note below)
├── ml/                         # Machine learning pipeline
│   ├── surrogate_models.py     # Performance & energy surrogate models
│   ├── anomaly_detection.py    # Microarchitectural anomaly detection
│   ├── energy_model.py         # Component-wise energy decomposition
│   └── optimization.py         # Multi-objective Pareto optimization
├── analysis/                   # Plotting and result analysis
│   ├── plot_dse.py
│   ├── plot_ml_performance.py
│   └── plot_anomaly.py
├── results/                    # Pre-generated simulation results (CSV)
│   ├── dse_results.csv
│   ├── ml_performance.csv
│   └── anomaly_results.csv
├── notebooks/
│   └── full_analysis.ipynb     # End-to-end reproducible notebook
├── docs/
│   └── framework_architecture.md
├── requirements.txt
└── README.md
````

> `scripts/submit_jobs.sh` is provided as an optional template for readers deploying this framework on their own HPC/SLURM cluster. **It was not the mechanism used to produce the results in the paper** — all reported results were generated on a single local Linux workstation (see [Build Notes & Reproducibility](#build-notes--reproducibility)).

---

## Installation

### Prerequisites

- gem5 **v23.1.0.0** built with ARM support (the version actually used to produce all reported results — see below)
- Python 3.8+ (results in the paper were generated with Python 3.12.3, scikit-learn 1.8.0, NumPy 2.4.4, pandas 3.0.2)
- ARM cross-compiler: `arm-none-eabi-gcc`

### Python Dependencies

````bash
pip install -r requirements.txt
````

### gem5 Build (ARM)

````bash
git clone https://github.com/gem5/gem5.git
cd gem5
git checkout v23.1.0.0
scons build/ARM/gem5.opt -j$(nproc)
````

> **Note:** All results reported in the paper were generated against gem5 **v23.1.0.0** (exact commit not recorded — see the paper's Table 9 for the full reproducibility specification). `configs/iot_se.py` targets this version directly; see [Build Notes & Reproducibility](#build-notes--reproducibility) below if you build against a different gem5 release and hit API differences.

### Cross-Compiling the Workload Kernels

The bare-metal kernels in `workloads/` are built with `arm-none-eabi-gcc` targeting
each core's ISA. They are compiled `-nostdlib -ffreestanding`, so they must be linked
against a minimal startup stub (`workloads/startup.s`, see below) rather than relying
on a hosted C runtime.

**`workloads/startup.s`** (provides the `_start` entry point and prevents the CPU
from executing undefined memory after `main()` returns):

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

**Build commands** (also encoded in `workloads/Makefile`):

````bash
mkdir -p workloads/bin

cd configs/IOT_Springer/

arm-none-eabi-gcc -O2 -mcpu=cortex-m4 -mthumb -nostdlib -ffreestanding \
  -o workloads/bin/fir_filter workloads/startup.s workloads/fir_filter.c -lgcc

arm-none-eabi-gcc -O2 -mcpu=cortex-m3 -mthumb -nostdlib -ffreestanding \
  -o workloads/bin/pid_control workloads/startup.s workloads/pid_control.c -lgcc

arm-none-eabi-gcc -O2 -mcpu=cortex-m0 -mthumb -nostdlib -ffreestanding \
  -o workloads/bin/fft_analysis workloads/startup.s workloads/fft_analysis.c -lgcc

arm-none-eabi-gcc -O2 -mcpu=cortex-m4 -mthumb -nostdlib -ffreestanding \
  -o workloads/bin/aes_encrypt workloads/startup.s workloads/aes_encrypt.c -lgcc -lc -lnosys

arm-none-eabi-gcc -O2 -mcpu=cortex-m0 -mthumb -nostdlib -ffreestanding \
  -o workloads/bin/ble_advertising workloads/startup.s workloads/ble_advertising.c -lgcc -lc -lnosys

arm-none-eabi-gcc -O2 -mcpu=cortex-m4 -mfpu=fpv4-sp-d16 -mfloat-abi=hard \
  -mthumb -nostdlib -ffreestanding \
  -o workloads/bin/sensor_fusion workloads/startup.s workloads/sensor_fusion.c -lgcc -lc -lnosys

cd ../../

````

- `-lgcc` is required on every target: `-nostdlib` excludes `libgcc`, which supplies
  the soft-float helper routines (`__aeabi_fmul`, `__aeabi_fadd`, `__aeabi_f2iz`, …)
  used by any kernel doing floating-point math (`fir_filter`, `pid_control`).
- `-lc -lnosys` is additionally required on kernels that call `memcpy`/`memset`
  (`aes_encrypt`, `ble_advertising`, `sensor_fusion`): `-lnosys` supplies the syscall
  stubs (`_exit`, `_sbrk`, …) that `libc` expects to link against, even though they
  are never called at runtime in SE mode.
- Omitting `workloads/startup.s` will still link (the linker just warns
  `cannot find entry symbol _start` and defaults the entry point to `0x8000`), but the
  binary will crash gem5 with `panic: Attempted to execute unknown instruction` shortly
  after `main()` returns, since nothing sets a valid return address. Always link
  `startup.s` first.

---

## Quick Start

### 1. Run a Single Workload

````bash
build/ARM/gem5.opt configs/iot_se.py \
  --cpu-type MinorCPU \
  --cmd workloads/bin/fir_filter \
  --l1d_size=16kB --l1i_size=16kB --l2_size=64kB
````

> `--cpu-type` accepts `TimingSimpleCPU` or `MinorCPU`. `--cmd` (not `--binary`) is the
> required flag for pointing at the compiled workload binary. **MinorCPU is the model
> used for the full 246-configuration sweep reported in the paper; TimingSimpleCPU is
> used only for the single-point CPU-model comparison (paper Table 12).**

### 2. Automated Design Space Sweep

````bash
python scripts/run_sweeps.py \
  --cores M0 M3 M4 M7 \
  --freqs 10 50 100 200 \
  --caches 4 16 64 \
  --output results/sweep_output/
````

> This produces the real 246-configuration ground-truth sweep (18 configs for M0, 36 for M3, 96 for M4, 96 for M7 — see paper Section 5.3), not the exhaustive/random/ML-sampling comparison itself. The sampling-budget comparison (Table 14, Figure 5) is a post-processing step over subsets of this sweep's output.

### 3. Extract ML Features

````bash
python scripts/extract_features.py \
  --stats-dir results/sweep_output/ \
  --output results/features.csv
````

### 4. Train Surrogate Models & Run DSE

````bash
python ml/surrogate_models.py \
  --features results/features.csv \
  --output results/ml_performance.csv
````

### 5. Run Anomaly Detection

````bash
python ml/anomaly_detection.py \
  --features results/features.csv \
  --output results/anomaly_results.csv
````

### 6. Generate All Plots

````bash
python analysis/plot_dse.py
python analysis/plot_ml_performance.py
python analysis/plot_anomaly.py
````

---

## Design Space Parameters

The framework explores **14 design parameters** spanning processor, memory, peripheral, and workload domains (matching the paper's Table 11 exactly):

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

> **Processing complexity is defined operationally:** *Low* = single-kernel execution with no peripheral activity (e.g., PID only); *Medium* = kernel execution with one active peripheral (e.g., FIR + ADC sampling); *High* = concurrent multi-kernel execution with two or more peripherals and inter-kernel communication (e.g., FFT + AES + BLE advertising).
>
> The **real 246-configuration sweep** reported as the paper's ground truth varies core type, clock frequency, and cache size only (with voltage held fixed per core); it does not exhaustively sweep all 14 parameters simultaneously. Extending the ML surrogate to the full 14-parameter (or larger) space is discussed as future work in the paper (Section 5.5.1).

---

## Build Notes & Reproducibility

The `configs/iot_se.py` script targets gem5 v23.1.0.0 directly. If you build against a
different gem5 release (e.g. an older v21.x checkout) and hit API differences, the
following fixes resolve them, in the order they surface:

1. **`AttributeError: Class BasicPioDevice has no parameter pio_size`**
   `pio_size` is not a valid `BasicPioDevice` constructor parameter in gem5 23.1.0 —
   a device's PIO address-range size is fixed internally. Remove `pio_size=...` from
   every peripheral device declaration in `_attach_peripherals()`.

2. **`AttributeError: 'int' object has no attribute 'endswith'` / `Error setting
   param BasicPioDevice.pio_latency`**
   `pio_latency` is a `Latency`-typed parameter (confirmed via
   `BasicPioDevice._params['pio_latency'].ptype` → `m5.params.Latency`), so it must be
   passed as a time-string (e.g. `"20ns"`, `"87ns"`, `"25us"`), not a bare int or
   cycle count.

3. **`fatal: Cannot instantiate an abstract SimObject (system.adc)`**
   `BasicPioDevice` is abstract in gem5 23.1.0 (no `read()`/`write()` implementation)
   and cannot be instantiated directly. Use `IsaFake` instead — a concrete stub
   device that occupies a PIO address range and responds to reads/writes with a
   fixed latency, without modeling real peripheral register behavior:
````python
   system.adc = IsaFake(pio_addr=0x10010000, pio_size=0x10, pio_latency="20ns")
   system.membus.mem_side_ports = system.adc.pio
````
   **Caveat:** `IsaFake` is a functional stub, not a behavioral peripheral model —
   reads return a fixed dummy value and writes are absorbed. It is sufficient for
   measuring CPU-side access-latency effects, but does not implement real ADC/UART/
   SPI/I2C register semantics, DMA, interrupt priorities, or clock-domain crossings.
   This is stated explicitly as a limitation in the paper (Section 3.2.4 and 6.2) —
   full behavioral peripheral models (`peripherals/*.py`) would be required for
   register-level functional accuracy, and are not what produced the reported results.

4. **`fatal condition !seWorkload occurred: Couldn't find appropriate workload
   object.`**
   gem5 23.1.0 requires `system.workload` to be explicitly set to a `SEWorkload`
   before the `Process` is created and assigned:
````python
   system.workload = SEWorkload.init_compatible(args.cmd)
````

5. **`panic: Attempted to execute unknown instruction`** after the workload
   completes — see [Cross-Compiling the Workload Kernels](#cross-compiling-the-workload-kernels)
   above: link `workloads/startup.s` into every binary so `main()` has a defined
   entry point and a controlled infinite loop to fall into on return, instead of
   executing undefined memory.

6. **Bounding simulation length.** Since the workload binaries hang in an infinite
   loop after `main()` returns (rather than issuing an OS-level exit syscall, which
   is unavailable in `-nostdlib` SE-mode binaries), simulations must be bounded from
   the gem5 side. Add an instruction cap in `iot_se.py`:
````python
   parser.add_argument("--maxinsts", type=int, default=50_000_000,
                       help="Max instructions before forcing simulation exit")
   # ...
   system.cpu.max_insts_any_thread = args.maxinsts
````
   This produces a clean `exit_event` (cause: *"a thread reached the max instruction
   count"*) instead of running indefinitely. Tune `--maxinsts` per workload if a
   kernel needs more headroom to reach a steady state before the cap is hit.

With all of the above applied, a representative clean run looks like:

[gem5-ML] Simulating Cortex-M4 @ 100MHz, L1=16kB, L2=64kB, V=1.0V
[gem5-ML] Workload: workloads/bin/aes_encrypt
src/sim/simulate.cc:199: info: Entering event queue @ 0. Starting simulation...
[gem5-ML] Simulation exit: a thread reached the max instruction count @ tick 16993520000

Harmless warnings that can be ignored: `No dot file generated` (needs `pydot`,
cosmetic only), `DRAM device capacity does not match the address range assigned`
(gem5 just uses the configured `mem_ranges`), and `Unknown operating system;
assuming Linux` (expected for a bare-metal, no-OS ELF binary in SE mode).

### Full Reproducibility Specification

All results reported in the paper (Tables 12, 14–17) were generated with:

| Component | Value |
|---|---|
| gem5 | v23.1.0.0, `build/ARM/gem5.opt` (commit not recorded) |
| Cross-compiler | `arm-none-eabi-gcc`, flags as listed above |
| ML pipeline | Python 3.12.3, scikit-learn 1.8.0, NumPy 2.4.4, pandas 3.0.2 |
| Random seeds | 42 (sklearn / feature extraction / autoencoder), 77 (fault-injection RNG) |
| Train/test split | Performance: 80/20, non-stratified (197/49 samples); Anomaly: 70/30 (172/74 samples) |
| Cross-validation | Not performed in this version (single deterministic split only) — stated as a limitation, not an aspirational claim |
| Simulation host | Single Linux workstation (**not** an HPC/SLURM cluster); 246 configs, ≈6.05 hrs total compute |

This exactly matches Table 9 of the paper. If you reproduce these results and get
different numbers, please open an issue with your gem5 commit, OS, and Python/package
versions — several of the fixes above are version-dependent.

### Running All Workloads

````bash
for wl in fir_filter pid_control fft_analysis aes_encrypt ble_advertising sensor_fusion; do
  echo "=== $wl ==="
  build/ARM/gem5.opt configs/iot_se.py \
    --cmd workloads/bin/$wl \
    --cpu-type MinorCPU \
    --outdir m5out/$wl
done
````

Then verify each run produced meaningful stats:

````bash
for wl in fir_filter pid_control fft_analysis aes_encrypt ble_advertising sensor_fusion; do
  echo "=== $wl ==="
  grep -E "sim_insts|sim_ticks|numCycles" m5out/$wl/stats.txt
done
````

---

## Supported Workload Kernels

| Kernel | Category | Complexity | In the reported 246-config sweep? |
|--------|----------|------------|:---:|
| FIR Filter (8-tap) | Sensing | O(n) | ✅ |
| PID Controller | Control | O(1) | ✅ |
| FFT (64-point) | Processing | O(n log n) | ✅ |
| AES-128 Encryption | Security | O(1) | ✅ |
| BLE Advertising | Communication | O(1) | ✅ |
| Kalman Filter Fusion | Sensing | O(k³) | ✅ |
| LZ77 Compression | Processing | O(n) | ⚠️ implemented in codebase, **not** part of the reported sweep |

---

<!-- ## Citation

````bibtex
@article{awais2026gem5ml,
  title     = {A gem5-based Framework for Analyzing IoT Microcontrollers with Peripherals and Firmware},
  author    = {Awais, Muhammad and Mushtaq, Maria and Naviner, Lirida and
               Haj Yahya, Jawad and Bruguier, Florent and Sklavos, Nicolas},
  journal   = {Springer Nature},
  year      = {2026},
  note      = {Best Paper Award, AISC 2026}
}
``` -->

---
# Testing on Zybo Zynq 7000 
  step 1 boot the board:
  sudo minicom -b 115200 -D /dev/ttyUSB1 -o

The paper's Section 5.7 hardware validation (measured +24.2% mean gem5-vs-silicon
overestimation, FIPS-197 AES correctness check) was performed on this board.
See Table 19/20b in the paper for the full hardware/software configuration and
per-kernel results.

## Funding

This work is part of the **SCAMA** (Secure-by-Design Computing Against Microarchitectural Attacks) project (ANR-23-CE39-0011), funded by the French National Research Agency (ANR).

---

## License

MIT License. See [LICENSE](LICENSE) for details.
