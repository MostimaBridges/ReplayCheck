"""Two native oracles, a producer that exits, and two independent consumers."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import gymnasium as gym
import numpy as np
from replaycheck import SyncSession

TASK = "InvertedPendulum-v5"
LIMITS = [5, 28, 17, 41]
SEEDS = [406, 173, 208, 809]
SAVE = 29
END = 149
W = np.array(
    [1.3314343425232393, 4.033981449480821, 0.2659802308193014, 0.8350512584925027]
)
POLICY = "v3-cem-jitter:" + hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
SPEC = {"returns": ("f8", (4,)), "completed": ("i8", (4,)), "weights": ("f8", (4,))}


def control(obs, rngs, branch):
    a = 3 * np.tanh(obs @ W)
    a += np.array([g.uniform(-0.01, 0.01) for g in rngs])
    a[2] = 2.95 + 0.02 * rngs[2].uniform(-1, 1)
    if branch:
        a[3] = 3
    return a.clip(-3, 3).astype("f")[:, None]


def worker(root, mode):
    oracle = mode in ("oracle", "alternate")
    branch = mode in ("alternate", "branch")
    path = root / "batch.rc"
    if mode in ("resume", "branch"):
        env = SyncSession.open(path, policy=POLICY, spec=SPEC)
        obs = env.observation
        rngs = env.generators
        d = env.trainer
        np.testing.assert_array_equal(d["weights"], W)
        pending = env.pending
        start = SAVE
    else:
        if oracle:
            env = gym.vector.SyncVectorEnv(
                [
                    lambda m=m: gym.make(
                        TASK, max_episode_steps=m, disable_env_checker=True
                    )
                    for m in LIMITS
                ],
                autoreset_mode=gym.vector.AutoresetMode.NEXT_STEP,
            )
            rngs = [
                np.random.default_rng(np.random.SeedSequence([s, i]).spawn(3)[2])
                for i, s in enumerate(SEEDS)
            ]
        else:
            env = SyncSession(TASK, LIMITS, interval=8)
        obs, _ = env.reset(seed=SEEDS.copy())
        if not oracle:
            rngs = env.generators
        d = dict(returns=np.zeros(4), completed=np.zeros(4, dtype="i8"), weights=W)
        start = 0
        pending = np.zeros(4, dtype=bool)
    records = []
    try:
        for tick in range(start + 1, END + 1):
            a = control(obs, rngs, branch and tick > SAVE)
            obs, r, t, c, _ = env.step(a)
            if np.any(r[pending] != 0) or np.any((t | c)[pending]):
                raise ValueError("pending lane executed")
            d["returns"] += r
            d["completed"] += t | c
            if tick > SAVE:
                records.append(
                    np.column_stack(
                        [a, obs, r, t, c, pending, d["returns"], d["completed"]]
                    )
                )
            d["returns"][t | c] = 0
            pending = t | c
            if mode == "save" and tick == SAVE:
                env.save(path, policy=POLICY, trainer=d)
                (root / "boundary.json").write_text(
                    json.dumps(dict(pid=os.getpid(), lanes=env.diagnostics), indent=2)
                )
                return
        np.savez_compressed(
            root / (mode + ".npz"),
            trace=np.array(records),
            draw=[g.random(8) for g in rngs],
            pid=os.getpid(),
        )
    finally:
        env.close()


def experiment(root):
    root.mkdir(exist_ok=False)
    for mode in ("oracle", "alternate", "save", "resume", "branch"):
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                str(root),
                "--worker",
                mode,
            ],
            check=True,
        )
    outputs = {}
    pids = {}
    for mode in ("oracle", "alternate", "resume", "branch"):
        with np.load(root / (mode + ".npz"), allow_pickle=False) as f:
            outputs[mode] = (f["trace"], f["draw"])
            pids[mode] = int(f["pid"])
    for a, b in [("oracle", "resume"), ("alternate", "branch")]:
        for x, y in zip(outputs[a], outputs[b]):
            if x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
                raise ValueError("native mismatch " + b)
    base = outputs["resume"][0]
    alt = outputs["branch"][0]
    if base[:, :3].tobytes() != alt[:, :3].tobytes() or np.array_equal(
        base[:, 3], alt[:, 3]
    ):
        raise ValueError("unexpected fork effects")
    results = dict(
        pids=pids,
        ticks=len(base),
        exact_native=True,
        isolated_branch=True,
        fields="action x theta dx dtheta reward terminated truncated reset_only accumulated_return episode_count".split(),
        terminal=base[:, :, 6].sum(0).astype(int).tolist(),
        truncated=base[:, :, 7].sum(0).astype(int).tolist(),
        resets=base[:, :, 8].sum(0).astype(int).tolist(),
        fork_terminal=alt[:, :, 6].sum(0).astype(int).tolist(),
    )
    if not all(sum(results[k]) > 0 for k in ("terminal", "truncated", "resets")):
        raise ValueError("insufficient coverage")
    (root / "summary.json").write_text(json.dumps(results, indent=2))
    print(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument(
        "--worker", choices=("oracle", "alternate", "save", "resume", "branch")
    )
    a = p.parse_args()
    if a.worker:
        worker(a.root, a.worker)
    else:
        experiment(a.root)
