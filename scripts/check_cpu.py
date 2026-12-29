"""Clean-build and compare the complete serial and Open MPI feature maps."""
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile

PROJECT = Path(__file__).resolve().parents[1] / "final_project"
SERIAL = PROJECT / "v1_serial"
MPI = [PROJECT / "v2_mpi_only" / name for name in ("2.1_broadcast_all", "2.2_scatter_halo")]


def run(directory, ranks=0):
    command = ["mpirun", "--oversubscribe", "-np", str(ranks)] if ranks else []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "output.bin"
        result = subprocess.run(
            command + ["./template"], cwd=directory, check=True, timeout=90,
            env=dict(os.environ, ALEXNET_CHECK_OUTPUT=str(path)),
            stdout=subprocess.PIPE, text=True,
        )
        shape = "shape: 13x13x256" if ranks else "[After LRN2] Dimensions: H=13, W=13, C=256"
        if shape not in result.stdout:
            raise ValueError(result.stdout)
        return struct.unpack(f"={13 * 13 * 256}f", path.read_bytes())


def main():
    for directory in [SERIAL, *MPI]:
        subprocess.run(["make", "clean"], cwd=directory, check=True)
        subprocess.run(["make", "-j2"], cwd=directory, check=True)

    reference = run(SERIAL)
    if not all(map(math.isfinite, reference)) or min(reference) == max(reference):
        raise ValueError("Invalid serial reference")
    for directory in MPI:
        for ranks in (1, 2, 4):
            actual = run(directory, ranks)
            for i, (x, y) in enumerate(zip(reference, actual)):
                if not math.isclose(x, y, rel_tol=1e-5, abs_tol=1e-6):
                    raise ValueError(f"{directory.name} np={ranks} value {i}: serial {x}, MPI {y}")
            print(f"{directory.name} np={ranks}: all {len(actual)} values match", flush=True)


if __name__ == "__main__":
    main()
