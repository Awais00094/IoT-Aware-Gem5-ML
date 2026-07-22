# Gem5-ML: A gem5-Based Framework for Analyzing IoT Microcontrollers with Peripherals and Firmware

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![gem5](https://img.shields.io/badge/gem5-21.0+-green.svg)](https://www.gem5.org/)

<!-- > **Best Paper Award — AISC 2026**  
> Muhammad Awais, Maria Mushtaq, Lirida Naviner, Jawad Haj Yahya, Florent Bruguier, Nicolas Sklavos  
> COMELEC, Télécom Paris, Institut Polytechnique de Paris
 -->
---

## Overview

**Gem5-ML** is a machine learning-enhanced, cycle-accurate simulation framework for IoT-class ARM Cortex-M microcontrollers. It extends gem5 with IoT-specific peripheral models, representative firmware workload kernels, ML-based surrogate models for design-space exploration (DSE), and microarchitectural anomaly detection.

### Key Results

| Metric | Value |
|--------|-------|
| DSE Speedup (vs. exhaustive) | **10×** |
| Pareto Front Coverage | **93%** |
| Performance Prediction Error | **2.8%** |
| Energy Prediction Error | **3.2%** |
| Anomaly Detection AUC-ROC | **≥ 0.89** |

---

## Repository Structure

```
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
│   └── submit_jobs.sh          # SLURM job submission template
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
```

---

## Installation

### Prerequisites

- gem5 v21.0+ built with ARM support
- Python 3.8+
- ARM cross-compiler: `arm-none-eabi-gcc`

### Python Dependencies

```bash
pip install -r requirements.txt
```

### gem5 Build (ARM)

```bash
git clone https://github.com/gem5/gem5.git
cd gem5
scons build/ARM/gem5.opt -j$(nproc)
```

---

## Quick Start

### 1. Run a Single Workload

```bash
gem5.opt configs/iot_se.py \
  --cpu-type=TimingSimpleCPU \
  --caches --l2cache \
  --cmd=workloads/bin/fir_filter \
  --l1d_size=16kB --l1i_size=16kB --l2_size=64kB
```

### 2. Automated Design Space Sweep

```bash
python scripts/run_sweeps.py \
  --cores M0 M3 M4 M7 \
  --freqs 10 50 100 200 \
  --caches 4 16 64 \
  --output results/sweep_output/
```

### 3. Extract ML Features

```bash
python scripts/extract_features.py \
  --stats-dir results/sweep_output/ \
  --output results/features.csv
```

### 4. Train Surrogate Models & Run DSE

```bash
python ml/surrogate_models.py \
  --features results/features.csv \
  --output results/ml_performance.csv
```

### 5. Run Anomaly Detection

```bash
python ml/anomaly_detection.py \
  --features results/features.csv \
  --output results/anomaly_results.csv
```

### 6. Generate All Plots

```bash
python analysis/plot_dse.py
python analysis/plot_ml_performance.py
python analysis/plot_anomaly.py
```

---

## Design Space Parameters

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
| Workload | Input data rate | 1–1000 samples/s |
| Workload | Processing complexity | Low, Medium, High |
| Workload | Communication interval | 1–60 minutes |

---

## Supported Workload Kernels

| Kernel | Category | Complexity |
|--------|----------|------------|
| FIR Filter (8-tap) | Sensing | O(n) |
| PID Controller | Control | O(1) |
| FFT (64-point) | Processing | O(n log n) |
| AES-128 Encryption | Security | O(1) |
| BLE Advertising | Communication | O(1) |
| LZ77 Compression | Processing | O(n) |
| Kalman Filter Fusion | Sensing | O(k³) |

---

<!-- ## Citation

```bibtex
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

## Funding

This work is part of the **SCAMA** (Secure-by-Design Computing Against Microarchitectural Attacks) project (ANR-23-CE39-0011), funded by the French National Research Agency (ANR).

---

## License

MIT License. See [LICENSE](LICENSE) for details.
