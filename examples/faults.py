"""Exercise semantic and file-integrity failures on temporary copies of a trusted case."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from replaycheck import CheckpointError, verify_sync
from replaycheck.sync import seal


def run(folder):
    scenarios = [
        (0, "damaged bytes", "checksum", lambda d: d.update(episode=0)),
        (0, "lost pending", "truncation", lambda d: d.update(flags=[False, False])),
        (
            1,
            "reset RNG changed",
            "initial",
            lambda d: d["reset_rng"]["state"].update(state=42),
        ),
        (1, "wrong episode offset", "clock", lambda d: d.update(offset=28)),
        (
            2,
            "missing controller RNG",
            "incomplete RNG",
            lambda d: d["rng"].pop("controller"),
        ),
        (
            2,
            "bad control",
            "invalid array",
            lambda d: d["log"][0]["action"].update(dtype="object"),
        ),
        (2, "clock disagreement", "elapsed", lambda d: d["end"].update(elapsed=99)),
        (3, "anchor dropped", "clock", lambda d: d.update(anchor=None)),
        (
            3,
            "wrong anchor state",
            "integration",
            lambda d: d["anchor"]["post"].update(integration="bad"),
        ),
        (
            3,
            "missing derived evidence",
            "xipos",
            lambda d: d["anchor"]["post"].pop("xipos"),
        ),
        (
            3,
            "bad reward",
            "step 25 mismatch reward",
            lambda d: d["log"][0]["result"].update(reward="bad"),
        ),
        (3, "wrong model", "model", lambda d: d["cfg"].update(model="bad")),
        (3, "wrong lane index", "index", lambda d: d.update(index=1)),
    ]
    records = []
    with TemporaryDirectory() as root:
        path = Path(root) / "tampered.rc"
        for i, name, needle, change in scenarios:
            x = json.loads((folder / "batch.rc").read_bytes())
            change(x["lanes"][i])
            blob = (
                json.dumps(x).encode()
                if name == "damaged bytes"
                else seal(x["header"], x["lanes"])
            )
            path.write_bytes(blob)
            try:
                verify_sync(path)
            except CheckpointError as err:
                if not str(err).startswith(f"lane {i}:") or needle not in str(err):
                    raise
                records.append(dict(lane=i, fault=name, error=str(err)))
            else:
                raise ValueError("false pass " + name)
    return records


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    rows = run(folder)
    with (folder / "faults.json").open("x") as f:
        json.dump(rows, f, indent=2)
    print(len(rows), "faults rejected with lane index")
