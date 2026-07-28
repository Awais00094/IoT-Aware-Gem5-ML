# configs/iot_se.py
# Main gem5 SE-mode configuration for IoT Cortex-M microcontroller simulation.
# Supports ARM Cortex-M0/M3/M4/M7, configurable cache hierarchy, memory-mapped
# IoT peripherals, and bare-metal workload kernels.
#
# Usage:
#   gem5.opt configs/iot_se.py --cpu=M4 --freq=100MHz --cache=16kB \
#            --cmd=workloads/bin/fir_filter

import m5
from m5.objects import *
from m5.util import addToPath
import argparse
import os
import sys

addToPath(os.path.join(os.path.dirname(__file__), '..'))

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="gem5 SE-mode IoT microcontroller simulation")

    parser.add_argument("--cpu", choices=["M0", "M3", "M4", "M7"],
                        default="M4", help="ARM Cortex-M core variant")
    parser.add_argument("--cpu-type", choices=["TimingSimpleCPU", "MinorCPU"],
                        default="TimingSimpleCPU", help="gem5 CPU model")
    parser.add_argument("--freq", default="100MHz",
                        help="CPU clock frequency (e.g. 10MHz, 100MHz, 200MHz)")
    parser.add_argument("--voltage", type=float, default=1.0,
                        help="Supply voltage in V (0.8-1.2)")

    parser.add_argument("--cache", default="16kB",
                        help="L1 I/D cache size (4kB, 16kB, 64kB)")
    parser.add_argument("--l1d_size", default=None)
    parser.add_argument("--l1i_size", default=None)
    parser.add_argument("--l2_size", default="64kB")
    parser.add_argument("--caches", action="store_true", default=True)
    parser.add_argument("--l2cache", action="store_true", default=True)
    parser.add_argument("--sram_size", default="64kB",
                        help="SRAM size (32kB-256kB)")
    parser.add_argument("--flash_size", default="256kB",
                        help="Flash size (128kB-1024kB)")

    parser.add_argument("--adc-res", type=int, default=12,
                        help="ADC resolution in bits (8, 10, 12)")
    parser.add_argument("--enable-uart", action="store_true", default=True)
    parser.add_argument("--enable-spi",  action="store_true", default=True)
    parser.add_argument("--enable-i2c",  action="store_true", default=False)

    parser.add_argument("--cmd", required=True,
                        help="Path to cross-compiled ARM binary")
    parser.add_argument("--options", default="",
                        help="Arguments passed to the workload binary")

    # parser.add_argument("--outdir", default="m5out",
    #                     help="gem5 stats output directory")
    
    parser.add_argument("--maxinsts", type=int, default=50_000_000,
                        help="Max instructions before forcing simulation exit")

    return parser.parse_args()


CORE_ISA = {
    "M0": "armv6m",
    "M3": "armv7m",
    "M4": "armv7em",
    "M7": "armv7em",
}

CORE_FREQ_MAX = {    # MHz
    "M0": 50,
    "M3": 100,
    "M4": 200,
    "M7": 400,
}


def build_system(args):
    system = System()
    system.clk_domain = SrcClockDomain()
    system.clk_domain.clock = args.freq
    system.clk_domain.voltage_domain = VoltageDomain(voltage=f"{args.voltage}V")

    system.mem_mode = "timing"
    system.mem_ranges = [AddrRange("256MB")]

    if args.cpu_type == "MinorCPU":
        system.cpu = MinorCPU()
    elif args.cpu_type == "TimingSimpleCPU":
        system.cpu = TimingSimpleCPU()
    
    # else:
    #     system.cpu = TimingSimpleCPU()
        
        
    system.cpu.max_insts_any_thread = args.maxinsts
    l1d = args.l1d_size or args.cache
    l1i = args.l1i_size or args.cache
    system.cpu.icache = Cache(size=l1i, assoc=4,
                              tag_latency=1, data_latency=1,
                              response_latency=1, mshrs=4, tgts_per_mshr=8)
    system.cpu.dcache = Cache(size=l1d, assoc=4,
                              tag_latency=1, data_latency=1,
                              response_latency=1, mshrs=4, tgts_per_mshr=8)

    system.l2cache = Cache(size=args.l2_size, assoc=8,
                           tag_latency=5, data_latency=5,
                           response_latency=5, mshrs=16, tgts_per_mshr=8)

    system.l2bus   = L2XBar()
    system.membus  = SystemXBar()

    system.cpu.icache.mem_side      = system.l2bus.cpu_side_ports
    system.cpu.dcache.mem_side      = system.l2bus.cpu_side_ports
    system.cpu.icache_port          = system.cpu.icache.cpu_side
    system.cpu.dcache_port          = system.cpu.dcache.cpu_side
    system.l2bus.mem_side_ports     = system.l2cache.cpu_side
    system.l2cache.mem_side         = system.membus.cpu_side_ports
    system.cpu.createInterruptController()

    system.mem_ctrl = MemCtrl()
    system.mem_ctrl.dram = DDR3_1600_8x8()
    system.mem_ctrl.dram.range = system.mem_ranges[0]
    system.mem_ctrl.port = system.membus.mem_side_ports

    _attach_peripherals(system, args)

    # --- SE workload ---
    # system.workload MUST be set to a SEWorkload before the Process is
    # created and assigned, or gem5 23.1.0 fails with:
    # "fatal condition !seWorkload occurred: Couldn't find appropriate
    # workload object." SEWorkload.init_compatible() inspects the ELF
    # binary and picks the right workload class (e.g. ArmSEWorkload)
    # automatically.
    system.workload = SEWorkload.init_compatible(args.cmd)

    process = Process()
    process.cmd = [args.cmd] + (args.options.split() if args.options else [])
    system.cpu.workload = process
    system.cpu.createThreads()

    system.system_port = system.membus.cpu_side_ports

    return system


def _attach_peripherals(system, args):
    """Attach memory-mapped IoT peripheral stubs to the system bus.

    BasicPioDevice is abstract in gem5 23.1.0 and cannot be instantiated
    directly. IsaFake is used instead: a concrete stub device that
    occupies a PIO address range and responds to reads/writes with a
    fixed latency, without modeling real peripheral register behavior.
    """

    system.adc = IsaFake(pio_addr=0x10010000, pio_size=0x10,
                          pio_latency="20ns")
    system.membus.mem_side_ports = system.adc.pio  # type: ignore

    system.gpio = IsaFake(pio_addr=0x10011000, pio_size=0x20,
                           pio_latency="1ns")
    system.membus.mem_side_ports = system.gpio.pio  # type: ignore

    if args.enable_uart:
        system.uart0 = IsaFake(pio_addr=0x10012000, pio_size=0x20,
                                pio_latency="87ns")
        system.membus.mem_side_ports = system.uart0.pio  # type: ignore

    if args.enable_spi:
        system.spi0 = IsaFake(pio_addr=0x10013000, pio_size=0x20,
                               pio_latency="10ns")
        system.membus.mem_side_ports = system.spi0.pio  # type: ignore

    if args.enable_i2c:
        system.i2c0 = IsaFake(pio_addr=0x10014000, pio_size=0x10,
                               pio_latency="25us")
        system.membus.mem_side_ports = system.i2c0.pio  # type: ignore

    system.timer0 = IsaFake(pio_addr=0x10015000, pio_size=0x10,
                             pio_latency="1ns")
    system.membus.mem_side_ports = system.timer0.pio  # type: ignore


if __name__ == "__m5_main__":
    args = parse_args()

    freq_mhz = int(args.freq.replace("MHz", ""))
    if freq_mhz > CORE_FREQ_MAX[args.cpu]:
        print(f"[WARN] {args.freq} exceeds Cortex-{args.cpu} maximum "
              f"({CORE_FREQ_MAX[args.cpu]} MHz). Proceeding anyway.")

    # m5.options.outdir = args.outdir
    
    system = build_system(args)
    root = Root(full_system=False, system=system)
    m5.instantiate()

    print(f"[gem5-ML] Simulating Cortex-{args.cpu} @ {args.freq}, "
          f"L1={args.cache}, L2={args.l2_size}, V={args.voltage}V")
    print(f"[gem5-ML] Workload: {args.cmd}")

    exit_event = m5.simulate()
    print(f"[gem5-ML] Simulation exit: {exit_event.getCause()} "
          f"@ tick {m5.curTick()}")