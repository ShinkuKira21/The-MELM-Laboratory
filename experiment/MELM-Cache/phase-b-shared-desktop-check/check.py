"""Read-only admission check for a proposed Phase B shared-desktop scope."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil

GIB = 2**30
MIB = 2**20
VRAM_FREE_START = 15 * GIB
VRAM_HEADROOM = GIB
VRAM_AGGREGATE_CAP = 14 * GIB + 3 * GIB // 4
HOST_RAM_START = 36 * GIB
HOST_RAM_STOP = 4 * GIB
SCRATCH_START = 128 * MIB
OUTPUT_CAP = 16 * MIB
WALL_CAP_SECONDS = 900
WATCHDOG_MAX_AGE_SECONDS = 30

PCI = "0000:03:00.0"
UNIQUE_ID = "7299936e0832e683"
DEVICE = Path("/sys/bus/pci/devices") / PCI
DRM_CLIENTS = Path("/sys/kernel/debug/dri/1/clients")
KFD_PROCESSES = Path("/sys/class/kfd/kfd/proc")
DISPLAY_ONLY = frozenset({"/usr/bin/gnome-shell", "/usr/bin/Xwayland"})
FROZEN = {
    "launch.json": "1b0749489ef5397ba71d6a82fde0c1fb980fb897a9a1c2fb4658d517bcdedba5",
    "inputs.json": "ad3f7fa2e1927aec07b70c94b7a778a7e32ad6c135eb89206b39295593f4a362",
}


@dataclass(frozen=True)
class Resources:
    vram_used: int
    vram_total: int
    ram_available: int
    scratch_free: int

    @property
    def free_vram(self):
        return self.vram_total - self.vram_used


def resource_stops(resources, *, before_load):
    if not 0 <= resources.vram_used <= resources.vram_total or min(
        resources.ram_available, resources.scratch_free,
    ) < 0:
        return ["invalid resource sample"]
    free_floor = VRAM_FREE_START if before_load else VRAM_HEADROOM
    ram_floor = HOST_RAM_START if before_load else HOST_RAM_STOP
    stops = []
    if resources.free_vram < free_floor:
        stops.append("device headroom below scope floor")
    if resources.vram_used > VRAM_AGGREGATE_CAP:
        stops.append("aggregate device VRAM over scope cap")
    if resources.ram_available < ram_floor:
        stops.append("available host RAM below scope floor")
    if before_load and resources.scratch_free < SCRATCH_START:
        stops.append("insufficient scratch at preflight")
    return stops


def client_stops(drm_clients, kfd_pids, owned_pids=frozenset()):
    if drm_clients is None or kfd_pids is None:
        return ["complete DRM and KFD client inventory unavailable"]
    stops = []
    if any(pid not in owned_pids and path not in DISPLAY_ONLY
           for pid, path in drm_clients.items()):
        stops.append("unreviewed graphics client on selected GPU")
    if set(kfd_pids) - set(owned_pids):
        stops.append("non-observer KFD client present")
    return stops


def monitor_stops(resources, *, drm_clients, kfd_pids, owned_pids, elapsed_seconds,
                  persisted_bytes, paging_delta, watchdog_age_seconds, desktop_ok):
    stops = resource_stops(resources, before_load=False)
    stops.extend(client_stops(drm_clients, kfd_pids, owned_pids))
    if paging_delta is None or paging_delta != 0:
        stops.append("paging detected or paging sample unavailable")
    if not desktop_ok or watchdog_age_seconds is None or not (
        0 <= watchdog_age_seconds < WATCHDOG_MAX_AGE_SECONDS
    ):
        stops.append("desktop watchdog missing, stale or reporting instability")
    if not 0 <= elapsed_seconds < WALL_CAP_SECONDS:
        stops.append("wall-clock cap reached or invalid clock")
    if not 0 <= persisted_bytes <= OUTPUT_CAP:
        stops.append("persisted output cap exceeded or unavailable")
    return stops


def check_hash(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"digest mismatch: {path.name}")


def verify_local_files(root):
    packet = root / "host29-smoke-01"
    for name, expected in FROZEN.items():
        check_hash(packet / name, expected)
    launch = json.loads((packet / "launch.json").read_text())
    for item in launch["files"].values():
        check_hash(root / item["worktree_path"], item["sha256"])
    lib_manifest = root / launch["files"]["library_manifest"]["worktree_path"]
    libs = json.loads(lib_manifest.read_text())
    for name, expected in libs.items():
        check_hash(Path(launch["pinned_library_host_directory"]) / name, expected)
    case_manifest = json.loads((packet / "inputs.json").read_text())
    for case in case_manifest["cases"].values():
        for mode in ("prompt", "continuation"):
            row = case[mode]
            check_hash(packet / row["filename"], row["sha256"])


def check_device():
    if DEVICE.resolve().name != PCI or (DEVICE / "unique_id").read_text().strip() != UNIQUE_ID:
        raise ValueError("selected GPU identity differs from reviewed packet")
    if not all((DEVICE / "drm" / name).exists() for name in ("card1", "renderD128")):
        raise ValueError("display or render node mapping differs from reviewed packet")
    actual = tuple((DEVICE / key).read_text().strip() for key in ("vendor", "device"))
    if actual != ("0x1002", "0x7550"):
        raise ValueError("selected GPU PCI vendor/device differs from reviewed packet")
    if (DEVICE / "drm" / "card1" / "dev").read_text().strip() != "226:1":
        raise ValueError("DRM client index differs from selected GPU")


def get_resources(scratch):
    mem_lines = Path("/proc/meminfo").read_text().splitlines()
    available = next((line for line in mem_lines if line.startswith("MemAvailable:")), None)
    if available is None:
        raise ValueError("host RAM sample unavailable")
    return Resources(
        int((DEVICE / "mem_info_vram_used").read_text()),
        int((DEVICE / "mem_info_vram_total").read_text()),
        int(available.split()[1]) * 1024,
        shutil.disk_usage(scratch).free,
    )


def review(root, scratch):
    stops = []
    checks = {}
    for label, operation in (("frozen_local_files", lambda: verify_local_files(root)),
                             ("gpu_identity", check_device)):
        try:
            operation()
            checks[label] = "pass"
        except (OSError, ValueError, KeyError) as error:
            checks[label] = str(error)
            stops.append(f"{label} failed")
    try:
        sample = get_resources(scratch)
        checks["resource_snapshot_mib"] = {
            "aggregate_vram_used": sample.vram_used // MIB,
            "free_vram": sample.free_vram // MIB,
            "available_host_ram": sample.ram_available // MIB,
            "free_scratch": sample.scratch_free // MIB,
        }
        stops.extend(resource_stops(sample, before_load=True))
    except (OSError, ValueError) as error:
        checks["resource_snapshot"] = str(error)
        stops.append("resource snapshot failed")
    try:
        with DRM_CLIENTS.open() as stream:
            stream.readline()
        checks["drm_inventory"] = "readable; host watchdog integration remains pending"
    except OSError as error:
        checks["drm_inventory"] = f"{error.strerror}: {DRM_CLIENTS}"
        stops.append("complete DRM graphics client inventory unavailable")
    try:
        pids = sorted(int(path.name) for path in KFD_PROCESSES.iterdir())
        checks["kfd_processes"] = pids
        if pids:
            stops.append("KFD client present before observer launch")
    except (OSError, ValueError) as error:
        checks["kfd_processes"] = str(error)
        stops.append("complete KFD client inventory unavailable")
    stops.append("review-only entry point; live watchdog and launch isolation require separate verification")
    return {
        "scope": "phase_b_host29_shared_desktop_review_only",
        "launch_permitted": False,
        "checks": checks,
        "stops": stops,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, default=Path("/tmp"))
    args = parser.parse_args()
    report = review(Path(__file__).resolve().parents[1], args.scratch)
    print(json.dumps(report, indent=2))
    # This review entry point has no runtime launch mode.
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
