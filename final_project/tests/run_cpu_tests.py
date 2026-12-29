#!/usr/bin/env python3
"""Build the CPU versions, run them and compare every output value with V1.

    python3 final_project/tests/run_cpu_tests.py

V1 (serial) is the reference. V2.1 (broadcast) and V2.2 (scatter + halo) run on
1, 2, 3, 4 and 7 processes; V2.2 also runs on 16, more processes than the 13
output rows, so that some own no rows. All versions get the same seed.

A value passes when |value - reference| <= ABS_TOL + REL_TOL * |reference|.
The row count must match too. test_partition.cpp checks the row arithmetic alone.
Uses only the Python standard library.

MPIRUN replaces the launcher, for example MPIRUN="mpiexec --oversubscribe".
"""
import argparse
import array
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
V1 = PROJECT / "v1_serial"
V21 = PROJECT / "v2_mpi_only" / "2.1_broadcast_all"
V22 = PROJECT / "v2_mpi_only" / "2.2_scatter_halo"

SHAPE = (13, 13, 256)
REL_TOL = 1e-5
ABS_TOL = 1e-6
SEEDS = (42, 7)                 # 42 is the default; 7 shows it is no special case
PROCESSES = (1, 2, 3, 4, 7)
MORE_THAN_ROWS = 16
TIMEOUT_S = 180                 # a wrong exchange can hang instead of failing

MPIRUN = shlex.split(os.environ.get("MPIRUN", "mpirun --oversubscribe"))
TIME = re.compile(r"(?:Forward Pass completed in|Execution Time:)\s*([\d.]+(?:e[+-]?\d+)?) ms")


class Failure(Exception):
    pass


def build(directory):
    # "clean" matters: a prebuilt binary is checked in under the same name.
    subprocess.run(["make", "clean", "all"], cwd=directory, check=True)


def test_partition():
    """The row arithmetic alone, for far more sizes than the network has."""
    with tempfile.TemporaryDirectory() as tmp:
        program = str(Path(tmp) / "test_partition")
        source = str(Path(__file__).with_name("test_partition.cpp"))
        subprocess.run(["g++", "-std=c++11", "-O2", "-Wall", "-Wextra", source, "-o", program],
                       check=True)
        if subprocess.run([program]).returncode != 0:
            raise Failure("row partitioning")


def run(directory, processes, seed):
    """Return (shape, values, milliseconds). processes=0 runs without MPI."""
    launcher = MPIRUN + ["-np", str(processes)] if processes else []
    with tempfile.TemporaryDirectory() as tmp:
        dump = Path(tmp) / "output.bin"
        command = launcher + ["./template", "--dump", str(dump)]
        if seed is not None:
            command += ["--seed", str(seed)]
        try:
            result = subprocess.run(command, cwd=directory, timeout=TIMEOUT_S, text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except subprocess.TimeoutExpired:
            raise Failure(f"no result after {TIMEOUT_S} s") from None
        if result.returncode != 0:
            message = [line for line in result.stderr.splitlines() if re.search(r"[A-Za-z]", line)]
            raise Failure(f"exit code {result.returncode}: {(message or ['no message'])[0][:120]}")
        if not dump.exists():
            raise Failure("no output file")
        header, _, body = dump.read_bytes().partition(b"\n")
    shape = tuple(int(n) for n in header.split())
    values = array.array("f")
    values.frombytes(body)
    if len(values) != math.prod(shape):
        raise Failure(f"{len(values)} values for shape {shape}")
    return shape, values, float(TIME.search(result.stdout).group(1))


def compare(reference, shape, values):
    """Raise Failure unless every value matches; return the largest difference."""
    if shape != SHAPE:
        same = matching_rows(reference, shape, values)
        raise Failure(f"{shape[0]} rows instead of {SHAPE[0]}, {same} of them right")
    largest, wrong = 0.0, 0
    for expected, actual in zip(reference, values):
        difference = abs(actual - expected)
        if not difference <= ABS_TOL + REL_TOL * abs(expected):    # also catches NaN
            wrong += 1
        largest = max(largest, difference)
    if wrong:
        same = matching_rows(reference, shape, values)
        raise Failure(f"{wrong} of {len(values)} values differ, "
                      f"{same} of {SHAPE[0]} rows right, largest difference {largest:.3g}")
    return largest


def matching_rows(reference, shape, values):
    row = SHAPE[1] * SHAPE[2]
    if shape[1:] != SHAPE[1:]:
        return 0
    return sum(
        all(abs(a - e) <= ABS_TOL + REL_TOL * abs(e)
            for e, a in zip(reference[r * row:(r + 1) * row], values[r * row:(r + 1) * row]))
        for r in range(min(shape[0], SHAPE[0])))


def check_reference(shape, values):
    if shape != SHAPE:
        raise Failure(f"V1 returned shape {shape}")
    if not all(map(math.isfinite, values)):
        raise Failure("V1 returned a value that is not finite")
    row = SHAPE[1] * SHAPE[2]
    rows = {values[r * row:(r + 1) * row].tobytes() for r in range(SHAPE[0])}
    if len(rows) != SHAPE[0]:
        raise Failure("V1 returned equal rows, which would hide misplaced ones")


def main():
    parser = argparse.ArgumentParser(description="Compare V2.1 and V2.2 with V1.")
    parser.add_argument("--no-build", action="store_true", help="use the binaries as they are")
    if not parser.parse_args().no_build:
        for directory in (V1, V21, V22):
            build(directory)

    test_partition()
    lines, timings, failed = [], [], 0

    def record(name, processes, seed, result, ok):
        nonlocal failed
        failed += not ok
        lines.append(f"| {name} | {processes} | {seed} | {'pass' if ok else 'FAIL'} | {result} |")
        print(f"{'pass' if ok else 'FAIL'}  {name}, {processes} process(es), seed {seed}: {result}",
              flush=True)

    references = {}
    for seed in SEEDS:
        shape, references[seed], ms = run(V1, 0, seed)
        check_reference(shape, references[seed])
        if seed == SEEDS[0]:
            timings.append(("V1 serial", 1, ms))
    if references[SEEDS[0]] == references[SEEDS[1]]:
        raise Failure("the seed has no effect")
    _, again, _ = run(V1, 0, None)
    record("V1 serial, no seed given", 1, "none", "bit for bit the seed 42 output",
           again == references[42])

    for name, directory in (("V2.1 broadcast", V21), ("V2.2 scatter + halo", V22)):
        cases = [(n, SEEDS[0]) for n in PROCESSES] + [(4, SEEDS[1])]
        if directory == V22:
            cases.append((MORE_THAN_ROWS, SEEDS[0]))
        for processes, seed in cases:
            try:
                shape, values, ms = run(directory, processes, seed)
                if seed == SEEDS[0]:
                    timings.append((name, processes, ms))
                largest = compare(references[seed], shape, values)
                record(name, processes, seed, f"largest difference {largest:.3g}", True)
            except Failure as problem:
                record(name, processes, seed, str(problem), False)

    report = [
        "## Output compared with V1",
        "",
        f"All {math.prod(SHAPE)} values, tolerance {ABS_TOL:g} + {REL_TOL:g} x |reference|.",
        "",
        "| Version | Processes | Seed | Result | Detail |",
        "|---|---|---|---|---|",
        *lines,
        "",
        "## Timings, for information only",
        "",
        f"One run each on this machine ({os.cpu_count()} cores). On GitHub that is a shared cloud "
        "runner with 4 cores or fewer, so these are not project results: more processes than "
        "cores share them, and other jobs may be running.",
        "",
        "| Version | Processes | Time (ms) |",
        "|---|---|---|",
        *(f"| {name} | {processes} | {ms:.0f} |" for name, processes, ms in timings),
        "",
    ]
    print("\n" + "\n".join(report))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
            summary.write("\n".join(report))
    if failed:
        print(f"{failed} comparison(s) failed")
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Failure as problem:
        sys.exit(f"FAIL  {problem}")
