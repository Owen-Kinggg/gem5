import m5
from pathlib import Path
from m5.objects import *
from m5.objects import CommMonitor
print("CommMonitor ports:", CommMonitor._ports)

repo_root = Path(__file__).resolve().parents[1]

system = System()
system.clk_domain = SrcClockDomain(clock="2GHz", voltage_domain=VoltageDomain())
system.mem_mode = "timing"
system.mem_ranges = [AddrRange("512MiB")]  # 直接用 MiB 避免警告

# CPU
system.cpu = TimingSimpleCPU()
system.cpu.createInterruptController()

# Bus
system.membus = SystemXBar()

# 正确连接：CPU 的 I/D 端口 -> membus 的 cpu_side
system.cpu.icache_port = system.membus.cpu_side_ports
system.cpu.dcache_port = system.membus.cpu_side_ports

system.cpu.interrupts[0].pio = system.membus.mem_side_ports
system.cpu.interrupts[0].int_requestor = system.membus.cpu_side_ports
system.cpu.interrupts[0].int_responder = system.membus.mem_side_ports

# Ramulator2
system.mem_ctrl = Ramulator2()
system.mem_ctrl.config_path = str(
    repo_root / "ext/ramulator2/ramulator2/3ddram_gem5.yaml"
)
#system.mem_ctrl.addr_range = system.mem_ranges[0]

# 在 membus 和 mem_ctrl 之间插一个 monitor（名字以你版本为准）
system.memmon = CommMonitor()

# 连接关系：membus -> memmon -> mem_ctrl
system.memmon.cpu_side_port = system.membus.mem_side_ports
system.memmon.mem_side_port = system.mem_ctrl.port

#system.mem_ctrl.port = system.membus.mem_side_ports

binary = str(repo_root / "my_test/add")

system.workload = SEWorkload.init_compatible(binary)

process = Process()
process.cmd = [binary]

system.cpu.workload = process
system.cpu.createThreads()
# system port
system.system_port = system.membus.cpu_side_ports

root = Root(full_system=False, system=system)
m5.instantiate()
exit_event = m5.simulate()
print(f"Exiting @ tick {m5.curTick()} because {exit_event.getCause()}")
