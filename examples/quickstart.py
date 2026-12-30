from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from replaycheck import SyncSession

with TemporaryDirectory() as folder:
    path = Path(folder) / "two.rc"
    with SyncSession("Swimmer-v5", [3, 10], interval=2) as w:
        w.reset(seed=[41, 52])
        for i in range(3):
            w.step(w.action_space.sample())
        w.save(path, policy="example", trainer={"count": np.int64(3)})
        expected = w.step(w.action_space.sample())
    with SyncSession.open(path, policy="example", spec={"count": ("i8", ())}) as r:
        print(r.diagnostics)
        assert r.pending.tolist() == [True, False]
        got = r.step(r.action_space.sample())
        assert all(a.tobytes() == b.tobytes() for a, b in zip(expected[:4], got[:4]))
        assert got[1][0] == 0 and not got[2][0] and not got[3][0]
        print("lane 0 reset, lane 1 advanced, all outputs matched")
