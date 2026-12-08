"""Compile the metadata reader and run it in the pinned image without GPU devices."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

from manifest import PACKET_SHA, REVISION, build, require


def command_output(command):
    return subprocess.check_output(command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="new directory for the two machine-readable artifacts")
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    workspace = source.parent
    packet_bytes = (workspace / "host29-smoke-01" / "launch.json").read_bytes()
    require(sha256(packet_bytes).hexdigest() == PACKET_SHA, "unexpected frozen launch packet")
    packet = json.loads(packet_bytes)
    lib = Path(packet["pinned_library_host_directory"])
    vendor = lib.parents[2] / "src/vendor/llama.cpp"
    require(command_output(["git", "-c", f"safe.directory={vendor}", "-C", str(vendor),
                            "rev-parse", "HEAD"]).decode().strip() == REVISION, "wrong llama.cpp revision")
    # The worktree may have independent edits. Verify that the parser headers match the pinned commit.
    for path in ("ggml/include/ggml.h", "ggml/include/gguf.h", "ggml/include/ggml-cpu.h"):
        require((vendor / path).read_bytes() == command_output(
            ["git", "-c", f"safe.directory={vendor}", "-C", str(vendor), "show", f"{REVISION}:{path}"]
        ), f"modified parser header: {path}")
    spec = packet["files"]["library_manifest"]
    libraries = (workspace / spec["worktree_path"]).read_bytes()
    require(sha256(libraries).hexdigest() == spec["sha256"], "library manifest changed")
    ggml = lib / "libggml-base.so"
    require(sha256(ggml.read_bytes()).hexdigest() == json.loads(libraries)[ggml.name],
            "pinned GGML parser library changed")
    require(not args.output_dir.exists(), "output directory already exists")

    with tempfile.TemporaryDirectory(prefix="melm-gguf-metadata-") as scratch:
        binary = Path(scratch) / "inspect"
        subprocess.run([
            "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
            f"-I{vendor / 'ggml/include'}", str(source / "inspect.cpp"), str(ggml),
            "-Wl,--allow-shlib-undefined", "-o", str(binary),
        ], check=True)
        command = ["docker", "run", "--rm", "--pull=never", "--runtime=runc", "--network", "none",
                   "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges"]
        mounts = [(binary, "/mnt/inspect"), (lib, "/mnt/libs")]
        mounts.extend((row["host_source"], f"/mnt/shard{index}") for index, row in enumerate(packet["shards"], 1))
        for host, target in mounts:
            command.extend(["--mount", f"type=bind,src={host},dst={target},readonly"])
        command.extend(["--entrypoint", "/bin/sh", packet["image"], "-ec", """
test ! -e /dev/kfd && test ! -e /dev/dri
export LD_LIBRARY_PATH=/mnt/libs:/opt/rocm/lib:/opt/rocm-7.1.1/lib/llvm/lib
/mnt/inspect /mnt/shard1
/mnt/inspect /mnt/shard2
"""])
        inventory = command_output(command)
    result = build(inventory, packet_bytes)
    args.output_dir.mkdir()
    (args.output_dir / "gguf-metadata.tsv").write_bytes(inventory)
    encoded = json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n"
    (args.output_dir / "expert-storage.json").write_text(encoded, encoding="utf-8")
    print(json.dumps(result["coverage"], sort_keys=True))


if __name__ == "__main__":
    main()
