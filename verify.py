"""Artifact-level checks, no installed simulation packages required."""

import csv
import json
from pathlib import Path
from hashlib import sha256
from statistics import median
from zipfile import ZipFile

root = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("do not use -O")
for line in (root / "SHA256SUMS").read_text().splitlines():
    checksum, name = line.split("  ", 1)
    assert sha256((root / name).read_bytes()).hexdigest() == checksum, name
for stack in "AB":
    base = root / "evidence" / stack
    batch = base / "batch"
    for oracle, trial in [("oracle", "resume"), ("alternate", "branch")]:
        with (
            ZipFile(batch / (oracle + ".npz")) as a,
            ZipFile(batch / (trial + ".npz")) as b,
        ):
            for name in ["trace.npy", "draw.npy"]:
                assert a.read(name) == b.read(name), name
    summary = json.loads((batch / "summary.json").read_text())
    assert summary["ticks"] == 120 and summary["isolated_branch"]
    faults = json.loads((batch / "faults.json").read_text())
    assert len(faults) == 13 and all(
        x["error"].startswith("lane " + str(x["lane"]) + ":") for x in faults
    )
    with (base / "timing.csv").open() as f:
        raw = list(csv.DictReader(f))
    with (base / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 20 and len(raw) == 180
    for r in rows:
        group = [
            x for x in raw if (x["length"], x["period"]) == (r["length"], r["period"])
        ]
        assert len(group) == 9 and int(r["length"]) == int(r["anchor"]) + int(
            r["suffix"]
        )
        assert all(x["bytes"] == r["bytes"] for x in group)
        for m in ("restore_us", "save_us"):
            assert float(r[m + "50"]) == median(float(x[m]) for x in group)
    with (base / "capture.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 45
    print(stack, "paired arrays match, 13 fault reports, 180 timings checked")
print("Release verification passed")
