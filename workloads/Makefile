# workloads/Makefile
# Cross-compile all IoT kernels for ARM Cortex-M targets.
# Requires: arm-none-eabi-gcc

CC      = arm-none-eabi-gcc
OBJCOPY = arm-none-eabi-objcopy
BINDIR  = bin

# Common flags
COMMON_FLAGS = -std=c99 -Wall -Wextra -Os -mthumb -ffreestanding -nostdlib \
               -ffunction-sections -fdata-sections \
               -Wl,--gc-sections

M0_FLAGS  = -mcpu=cortex-m0
M3_FLAGS  = -mcpu=cortex-m3
M4_FLAGS  = -mcpu=cortex-m4 -mfpu=fpv4-sp-d16 -mfloat-abi=hard
M7_FLAGS  = -mcpu=cortex-m7 -mfpu=fpv5-d16  -mfloat-abi=hard

# Default: build all kernels for M4
all: $(BINDIR) \
     $(BINDIR)/fir_filter_m4 \
     $(BINDIR)/fir_filter_m0 \
     $(BINDIR)/pid_control_m3 \
     $(BINDIR)/fft_analysis_m0 \
     $(BINDIR)/fft_analysis_m4 \
     $(BINDIR)/aes_encrypt_m4 \
     $(BINDIR)/sensor_fusion_m4 \
     $(BINDIR)/ble_advertising_m0

$(BINDIR):
	mkdir -p $(BINDIR)

# FIR Filter
$(BINDIR)/fir_filter_m4: fir_filter.c
	$(CC) $(COMMON_FLAGS) $(M4_FLAGS) -o $@ $<

$(BINDIR)/fir_filter_m0: fir_filter.c
	$(CC) $(COMMON_FLAGS) $(M0_FLAGS) -mfloat-abi=soft -o $@ $<

# PID Controller
$(BINDIR)/pid_control_m3: pid_control.c
	$(CC) $(COMMON_FLAGS) $(M3_FLAGS) -o $@ $<

# FFT Analysis
$(BINDIR)/fft_analysis_m0: fft_analysis.c
	$(CC) $(COMMON_FLAGS) $(M0_FLAGS) -o $@ $<

$(BINDIR)/fft_analysis_m4: fft_analysis.c
	$(CC) $(COMMON_FLAGS) $(M4_FLAGS) -o $@ $<

# AES Encryption
$(BINDIR)/aes_encrypt_m4: aes_encrypt.c
	$(CC) $(COMMON_FLAGS) $(M4_FLAGS) -o $@ $<

# Sensor Fusion
$(BINDIR)/sensor_fusion_m4: sensor_fusion.c
	$(CC) $(COMMON_FLAGS) $(M4_FLAGS) -o $@ $<

# BLE Advertising
$(BINDIR)/ble_advertising_m0: ble_advertising.c
	$(CC) $(COMMON_FLAGS) $(M0_FLAGS) -o $@ $<

clean:
	rm -rf $(BINDIR)

.PHONY: all clean
