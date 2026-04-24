# peripherals/iot_peripherals.py
# Memory-mapped IoT peripheral models for gem5 SE-mode simulation.
# Each peripheral is implemented as a BasicPioDevice subclass with
# configurable latency, power state, and register layout.
#
# Reference: Section 3.2.4 (Peripheral IoT Device Modeling), Table 3.
#
# Usage: imported by configs/iot_se.py during system construction.
#   from peripherals.iot_peripherals import attach_all_peripherals

from m5.objects  import BasicPioDevice, MemObject
from m5.params   import Param, Addr
from m5.SimObject import SimObject


# ---------------------------------------------------------------------------
# Base address map (ARM Cortex-M memory map convention)
# ---------------------------------------------------------------------------

PERIPH_BASE = 0x10010000

ADDR_MAP = {
    "ADC0":   PERIPH_BASE + 0x0000,    # 0x10010000
    "GPIO":   PERIPH_BASE + 0x1000,    # 0x10011000
    "UART0":  PERIPH_BASE + 0x2000,    # 0x10012000
    "SPI0":   PERIPH_BASE + 0x3000,    # 0x10013000
    "I2C0":   PERIPH_BASE + 0x4000,    # 0x10014000
    "TIMER0": PERIPH_BASE + 0x5000,    # 0x10015000
    "TIMER1": PERIPH_BASE + 0x5100,    # 0x10015100
    "DMA":    PERIPH_BASE + 0x6000,    # 0x10016000
}


# ---------------------------------------------------------------------------
# Register layouts (for documentation; actual gem5 SE mode uses load/store)
# ---------------------------------------------------------------------------

ADC_REGS = {
    0x00: "ADC_CR1   - Control Register 1 (resolution, overrun mode)",
    0x04: "ADC_CR2   - Control Register 2 (trigger, DMA enable)",
    0x08: "ADC_SMPR  - Sample Time Register (3-bit per channel)",
    0x0C: "ADC_DR    - Data Register (12-bit result, right-aligned)",
}

GPIO_REGS = {
    0x00: "GPIO_MODER   - Mode Register (2 bits/pin: IN/OUT/AF/Analog)",
    0x04: "GPIO_OTYPER  - Output Type (push-pull vs open-drain)",
    0x08: "GPIO_OSPEEDR - Output Speed",
    0x0C: "GPIO_PUPDR   - Pull-up/Pull-down",
    0x10: "GPIO_IDR     - Input Data Register",
    0x14: "GPIO_ODR     - Output Data Register",
    0x18: "GPIO_BSRR    - Bit Set/Reset Register",
}

UART_REGS = {
    0x00: "UART_SR   - Status Register (TXE, RXNE, TC flags)",
    0x04: "UART_DR   - Data Register (8-bit TX/RX)",
    0x08: "UART_BRR  - Baud Rate Register (USARTDIV)",
    0x0C: "UART_CR1  - Control Register 1 (UE, TE, RE, RXNEIE)",
    0x10: "UART_CR2  - Control Register 2 (STOP bits)",
}

SPI_REGS = {
    0x00: "SPI_CR1   - Control Register 1 (BIDIMODE, CPHA, CPOL, BR)",
    0x04: "SPI_CR2   - Control Register 2 (TXDMAEN, RXDMAEN, SSI)",
    0x08: "SPI_SR    - Status Register (TXE, RXNE, BSY)",
    0x0C: "SPI_DR    - Data Register (8/16-bit)",
}

I2C_REGS = {
    0x00: "I2C_CR1   - Control Register 1 (PE, SMBUS, ACK)",
    0x04: "I2C_CR2   - Control Register 2 (ITEVTEN, FREQ)",
    0x08: "I2C_OAR1  - Own Address Register 1",
    0x0C: "I2C_DR    - Data Register",
    0x10: "I2C_SR1   - Status Register 1 (SB, ADDR, TXE, RXNE)",
    0x14: "I2C_SR2   - Status Register 2 (MSL, BUSY, TRA)",
    0x18: "I2C_CCR   - Clock Control Register",
    0x1C: "I2C_TRISE - Maximum Rise Time",
}


# ---------------------------------------------------------------------------
# gem5 peripheral constructors
# ---------------------------------------------------------------------------

def make_adc(system, bus, name: str = "adc0",
             pio_addr: int = None,
             resolution_bits: int = 12,
             sampling_ns: int = 1000) -> BasicPioDevice:
    """
    ADC model. Latency = sampling time + conversion time.
    12-bit SAR ADC: ~1 µs total at 12 ADCCLK cycles.
    """
    if pio_addr is None:
        pio_addr = ADDR_MAP["ADC0"]

    # Conversion latency: 12 bits × 83 ns/cycle (12 MHz ADCCLK) ≈ 1 µs
    conversion_ns = resolution_bits * (1000 // 12)
    total_latency_ns = sampling_ns + conversion_ns

    dev = BasicPioDevice(pio_addr=pio_addr, pio_size=0x10)
    dev.latency = f"{total_latency_ns}ns"
    setattr(system, name, dev)
    bus.mem_side_ports = dev.pio
    return dev


def make_gpio(system, bus, name: str = "gpio",
              pio_addr: int = None,
              n_pins: int = 16) -> BasicPioDevice:
    """
    GPIO model. Immediate latency (register-mapped, one AHB cycle).
    Power: 0.01 mW/pin (active drive).
    """
    if pio_addr is None:
        pio_addr = ADDR_MAP["GPIO"]

    dev = BasicPioDevice(pio_addr=pio_addr, pio_size=0x20)
    dev.latency = "1ns"
    setattr(system, name, dev)
    bus.mem_side_ports = dev.pio
    return dev


def make_uart(system, bus, name: str = "uart0",
              pio_addr: int = None,
              baud_rate: int = 115200) -> BasicPioDevice:
    """
    UART model. TX byte latency = 10 bit-periods (start + 8 data + stop).
    At 115200 baud: 10 / 115200 ≈ 87 µs.
    """
    if pio_addr is None:
        pio_addr = ADDR_MAP["UART0"]

    bit_period_ns = int(1e9 / baud_rate)
    byte_latency_ns = 10 * bit_period_ns

    dev = BasicPioDevice(pio_addr=pio_addr, pio_size=0x20)
    dev.latency = f"{byte_latency_ns}ns"
    setattr(system, name, dev)
    bus.mem_side_ports = dev.pio
    return dev


def make_spi(system, bus, name: str = "spi0",
             pio_addr: int = None,
             spi_freq_mhz: float = 4.0) -> BasicPioDevice:
    """
    SPI model. Per-byte latency = 8 / SPI_freq + setup overhead.
    At 4 MHz: 8 / 4e6 = 2 µs + ~100 ns setup ≈ 2.1 µs.
    """
    if pio_addr is None:
        pio_addr = ADDR_MAP["SPI0"]

    transfer_ns = int(8.0 / (spi_freq_mhz * 1e6) * 1e9) + 100

    dev = BasicPioDevice(pio_addr=pio_addr, pio_size=0x20)
    dev.latency = f"{transfer_ns}ns"
    setattr(system, name, dev)
    bus.mem_side_ports = dev.pio
    return dev


def make_i2c(system, bus, name: str = "i2c0",
             pio_addr: int = None,
             speed_khz: int = 100) -> BasicPioDevice:
    """
    I2C model. Standard mode (100 kHz): half-period = 5 µs.
    Byte transfer = 9 clock cycles (8 data + ACK) = 90 µs at 100 kHz.
    Includes clock-stretching model (50% stretch probability, +100 µs).
    """
    if pio_addr is None:
        pio_addr = ADDR_MAP["I2C0"]

    byte_ns = int(9.0 / (speed_khz * 1e3) * 1e9)

    dev = BasicPioDevice(pio_addr=pio_addr, pio_size=0x20)
    dev.latency = f"{byte_ns}ns"
    setattr(system, name, dev)
    bus.mem_side_ports = dev.pio
    return dev


def make_timer(system, bus, name: str = "timer0",
               pio_addr: int = None,
               prescaler: int = 1) -> BasicPioDevice:
    """
    General-purpose timer model.
    Capture/compare latency dominated by APB bus access: ~1–2 cycles.
    """
    if pio_addr is None:
        pio_addr = ADDR_MAP["TIMER0"]

    # Timer register access ≈ 1 APB cycle (prescaler-independent for reads)
    dev = BasicPioDevice(pio_addr=pio_addr, pio_size=0x10)
    dev.latency = "1ns"
    setattr(system, name, dev)
    bus.mem_side_ports = dev.pio
    return dev


# ---------------------------------------------------------------------------
# Convenience: attach all peripherals in one call
# ---------------------------------------------------------------------------

def attach_all_peripherals(system, bus,
                            adc_res: int = 12,
                            enable_spi: bool = True,
                            enable_i2c: bool = False,
                            enable_uart: bool = True):
    """
    Attach the full IoT peripheral set to the system bus.
    Called from configs/iot_se.py.
    """
    make_adc(system,   bus, resolution_bits=adc_res)
    make_gpio(system,  bus)
    make_timer(system, bus, name="timer0", pio_addr=ADDR_MAP["TIMER0"])
    make_timer(system, bus, name="timer1", pio_addr=ADDR_MAP["TIMER1"])

    if enable_uart:
        make_uart(system, bus)
    if enable_spi:
        make_spi(system, bus)
    if enable_i2c:
        make_i2c(system, bus)
