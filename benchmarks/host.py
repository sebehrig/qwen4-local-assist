"""Collect Linux host and engine counters with no elevated access."""

import os
from pathlib import Path
import platform
import re


def read(path):
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def memory_values(path, keys):
    return {match[1]: int(match[2]) for match in
            re.finditer(r"^(\w+):\s+(\d+) kB$", read(path), re.MULTILINE) if match[1] in keys}


def host_info():
    cpu = re.search(r"^model name\s*:\s*(.+)$", read("/proc/cpuinfo"), re.MULTILINE)
    os_version = platform.freedesktop_os_release()
    return {
        "os": os_version.get("PRETTY_NAME"),
        "kernel": platform.release(),
        "cpu": cpu[1] if cpu else None,
        "logical_cpu_count": os.cpu_count(),
        "memory_kib": memory_values("/proc/meminfo", {"MemTotal", "SwapTotal"}),
        "power_profile": read("/sys/firmware/acpi/platform_profile") or None,
        "cpu_energy_preference": read(
            "/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference"
        ) or None,
        "page_bytes": os.sysconf("SC_PAGE_SIZE"),
    }


def gpu_counters(pid):
    clients = {}
    try:
        descriptors = list(Path(f"/proc/{pid}/fdinfo").iterdir())
    except OSError:
        return clients
    for descriptor in descriptors:
        fields = dict(line.split(":\t", 1) for line in read(descriptor).splitlines() if ":\t" in line)
        if "drm-client-id" not in fields:
            continue
        client = (fields.get("drm-pdev"), fields["drm-client-id"])
        clients[client] = {
            key.removeprefix("drm-cycles-"): int(value) for key, value in fields.items()
            if key.startswith("drm-cycles-") and value.isdecimal()
        }
    return clients


def resources(pid):
    vm = {match[1]: int(match[2]) for match in
          re.finditer(r"^(pswpin|pswpout|pgmajfault) (\d+)$", read("/proc/vmstat"), re.MULTILINE)}
    return vm, gpu_counters(pid)


def resource_delta(before, after, pid):
    vm_before, gpu_before = before
    vm_after, gpu_after = after
    cycles = {}
    for client in gpu_before.keys() & gpu_after.keys():
        start, end = gpu_before[client], gpu_after[client]
        for engine in start.keys() & end.keys():
            cycles[engine] = cycles.get(engine, 0) + max(0, end[engine] - start[engine])
    return {
        "system_vm_delta": {key: vm_after[key] - vm_before[key] for key in sorted(vm_before.keys() & vm_after.keys())},
        "gpu_busy_cycles": cycles or None,
        "server_memory_kib_after": memory_values(f"/proc/{pid}/status", {"VmRSS", "VmHWM", "VmSwap"}),
        "system_memory_kib_after": memory_values("/proc/meminfo", {"MemAvailable", "SwapFree"}),
    }
