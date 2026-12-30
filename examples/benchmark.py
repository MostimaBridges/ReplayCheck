"""Measure full and rolling replay, including file IO and new vector creation."""

import argparse
import csv
from pathlib import Path
from time import perf_counter_ns
from tempfile import TemporaryDirectory
import numpy as np
import gymnasium as gym
from replaycheck import SyncSession

LENGTHS = (8, 63, 255, 1023, 4095)
MODES = (0, 16, 64, 256)
TASK = "Swimmer-v5"
LIMIT = 4100


def write(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def native():
    return gym.vector.SyncVectorEnv(
        [lambda: gym.make(TASK, max_episode_steps=LIMIT, disable_env_checker=True)]
    )


def run(out, reps):
    out.mkdir(exist_ok=False)
    rng = np.random.default_rng(198)
    a = rng.uniform(-0.45, 0.45, (LIMIT, 1, 2)).astype("f")
    records = []
    with TemporaryDirectory() as root:
        sessions = {p: SyncSession(TASK, [LIMIT], interval=p or None) for p in MODES}
        oracle = native()
        oracle.reset(seed=[301])
        gold = []
        for x in a:
            gold.append([z.tobytes() for z in oracle.step(x)[:4]])
        oracle.close()
        for s in sessions.values():
            s.reset(seed=[301])
        previous = 0
        for length in LENGTHS:
            for j in range(previous, length):
                for s in sessions.values():
                    if [z.tobytes() for z in s.step(a[j])[:4]] != gold[j]:
                        raise ValueError("record drift")
            previous = length
            for rep in range(-1, reps):
                for idx in rng.permutation(len(MODES)):
                    p = MODES[idx]
                    s = sessions[p]
                    path = Path(root) / f"{length}-{p}-{rep}.rc"
                    tic = perf_counter_ns()
                    s.save(path, policy="bench", trainer={})
                    mid = perf_counter_ns()
                    r = SyncSession.open(path, policy="bench", spec={})
                    end = perf_counter_ns()
                    with r:
                        d = r.diagnostics[0]
                        if (
                            s.observation.tobytes() != r.observation.tobytes()
                            or d != s.diagnostics[0]
                        ):
                            raise ValueError("boundary mismatch")
                        if [z.tobytes() for z in r.step(a[length])[:4]] != gold[length]:
                            raise ValueError("next step mismatch")
                    if rep >= 0:
                        records.append(
                            dict(
                                length=length,
                                period=p,
                                rep=rep,
                                anchor=d["anchor"],
                                suffix=d["suffix"],
                                bytes=path.stat().st_size,
                                save_us=(mid - tic) / 1000,
                                restore_us=(end - mid) / 1000,
                            )
                        )
                    path.unlink()
            print(length, flush=True)
        for s in sessions.values():
            s.close()
    write(out / "timing.csv", records)
    summary = []
    for n in LENGTHS:
        for p in MODES:
            group = [r for r in records if r["length"] == n and r["period"] == p]
            row = {
                key: group[0][key]
                for key in ("length", "period", "anchor", "suffix", "bytes")
            }
            for metric in ("restore_us", "save_us"):
                for q in (50, 95):
                    row[metric + str(q)] = float(
                        np.percentile([r[metric] for r in group], q)
                    )
            summary.append(row)
    write(out / "summary.csv", summary)
    results = []
    for rep in range(-1, reps):
        for i in rng.permutation(5):
            p = (-1, *MODES)[i]
            s = native() if p == -1 else SyncSession(TASK, [LIMIT], interval=p or None)
            s.reset(seed=[301])
            start = perf_counter_ns()
            for x in a[:512]:
                o = s.step(x)
            us = (perf_counter_ns() - start) / 1000
            if [z.tobytes() for z in o[:4]] != gold[511]:
                raise ValueError("capture drift")
            s.close()
            if rep >= 0:
                results.append(dict(period=p, rep=rep, us_per_tick=us / 512))
    write(out / "capture.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--reps", type=int, default=9)
    opt = parser.parse_args()
    run(opt.out, opt.reps)
