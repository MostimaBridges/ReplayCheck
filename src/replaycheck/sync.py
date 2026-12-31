"""Checked Gymnasium SyncVectorEnv restart for a narrow set of pinned tasks."""

from contextlib import contextmanager
import gymnasium as gym
import mujoco as mj
import numpy as np
from .core import (
    CheckpointError,
    LIMIT,
    boundary,
    canonical,
    config,
    digest,
    pack,
    persist,
    read_json,
    require,
    runtime,
    signature,
    state,
    unpack,
)

SCHEMA = "replaycheck/4.sync"
TASKS = ("InvertedPendulum-v5", "Swimmer-v5", "Ant-v5", "Humanoid-v5", "HalfCheetah-v5")
PAIRS = {("1.2.2", "3.3.7"), ("1.4.0", "4.2.0")}
DTYPES = (
    "|b1",
    "|i1",
    "|u1",
    "<i2",
    "<i4",
    "<i8",
    "<u2",
    "<u4",
    "<u8",
    "<f2",
    "<f4",
    "<f8",
)
MODE = gym.vector.AutoresetMode.NEXT_STEP


@contextmanager
def lane(i):
    try:
        yield
    except Exception as exc:
        raise CheckpointError(f"lane {i}: {exc}") from exc


def integer(x, lo=0, hi=2**63 - 1):
    return type(x) is int and lo <= x <= hi


def check(task, limits, interval):
    require((gym.__version__, mj.__version__) in PAIRS, "unsupported library pair")
    check_layout(task, limits, interval)


def check_layout(task, limits, interval):
    require(task in TASKS, "unsupported task")
    require(
        type(limits) is list
        and integer(len(limits), 1, 32)
        and all(integer(n, 1, 50000) for n in limits),
        "invalid lane limits",
    )
    require(interval is None or integer(interval, 1, 50000), "invalid interval")


def mark(w, o):
    b = boundary(w)
    b["integration"] = digest(canonical(b["integration"]))
    b["obs"] = signature(o)
    return b


def result(w, o, r, t, c):
    d = w.unwrapped.data
    return dict(
        obs=signature(o),
        qpos=signature(d.qpos),
        qvel=signature(d.qvel),
        reward=signature(float(r)),
        terminated=bool(t),
        truncated=bool(c),
    )


def compare(saved, current, label):
    for k, v in current.items():
        require(saved.get(k) == v, f"{label} mismatch {k}")
    require(current == saved, f"{label} fields mismatch")


def pcg(rng):
    require(type(rng.bit_generator) is np.random.PCG64, "only PCG64 is supported")
    return rng.bit_generator.state


def rng_set(g, s):
    require(s.get("bit_generator") == "PCG64", "wrong RNG type")
    g.bit_generator.state = s
    require(pcg(g) == s, "invalid RNG state")


def validate(a, space):
    require(
        a.dtype.str in ("<f4", "<f8")
        and a.shape == space.shape
        and np.isfinite(a).all(),
        "invalid action",
    )
    require((a >= space.low).all() and (a <= space.high).all(), "out of bounds")
    return a


def decode(d, shape=None, allowed=DTYPES):
    require(
        set(d) == {"dtype", "shape", "data"} and d["dtype"] in allowed,
        "invalid array metadata",
    )
    dims = d["shape"]
    require(
        type(dims) is list
        and len(dims) <= 16
        and all(integer(n, 0, LIMIT) for n in dims),
        "invalid dimensions",
    )
    require(shape is None or dims == list(shape), "shape mismatch")
    return unpack(d)


def seal(header, lanes):
    hashes = [digest(canonical(d)) for d in lanes]
    return canonical(
        dict(
            header=header,
            lanes=lanes,
            hashes=hashes,
            root=digest(canonical([header, hashes])),
        )
    )


def parse(path, *, check_runtime=True):
    x = read_json(path)
    require(set(x) == {"header", "lanes", "hashes", "root"}, "bad envelope")
    h = x["header"]
    require(
        h["schema"] == SCHEMA and h["mode"] == "NEXT_STEP", "unsupported mode/schema"
    )
    if check_runtime:
        require(h["runtime"] == runtime(), "runtime mismatch")
        check(h["task"], h["limits"], h["interval"])
    else:
        check_layout(h["task"], h["limits"], h["interval"])
    require(
        integer(h["ticks"])
        and type(h["policy"]) is str
        and 0 < len(h["policy"]) <= 512,
        "invalid header",
    )
    require(len(h["limits"]) == len(x["lanes"]) == len(x["hashes"]), "wrong lane count")
    for i, d in enumerate(x["lanes"]):
        with lane(i):
            require(digest(canonical(d)) == x["hashes"][i], "checksum mismatch")
            require(d["index"] == i, "index mismatch")
    require(
        digest(canonical([h, x["hashes"]])) == x["root"], "header checksum mismatch"
    )
    return h, x["lanes"]


class SyncSession(gym.vector.VectorWrapper):
    """Native NEXT_STEP vector with per-lane rolling or full episode records."""

    def __init__(self, task, limits, *, interval=None):
        limits = list(limits)
        check(task, limits, interval)
        v = gym.vector.SyncVectorEnv(
            [
                lambda n=n: gym.make(
                    task, max_episode_steps=n, disable_env_checker=True
                )
                for n in limits
            ],
            copy=True,
            autoreset_mode=MODE,
        )
        super().__init__(v)
        self.task, self.limits, self.interval = task, limits, interval
        self.ready = False
        self.ticks = 0
        self.trainer = {}
        self.generators = []
        self._records = []
        self.policy = None
        try:
            self._cfg = [config(w) for w in v.envs]
        except Exception:
            v.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    @property
    def observation(self):
        require(self.ready, "reset required")
        return self._obs.copy()

    @property
    def pending(self):
        require(self.ready, "reset required")
        return self.env._autoreset_envs.copy()

    @property
    def diagnostics(self):
        return [
            dict(
                index=i,
                episode=d["episode"],
                elapsed=w._elapsed_steps,
                anchor=d["anchor"]["step"] if d["anchor"] else 0,
                suffix=len(d["log"]),
                pending=bool(self.pending[i]),
            )
            for i, (w, d) in enumerate(zip(self.env.envs, self._records))
        ]

    def _begin(self, i, w, seed, episode, before, o):
        return dict(
            index=i,
            seed=seed,
            episode=episode,
            offset=self.ticks,
            reset_rng=before,
            initial=mark(w, o),
            after_reset=pcg(w.np_random),
            anchor=None,
            log=[],
        )

    def reset(self, *, seed=None, options=None):
        require(
            options is None
            and type(seed) is list
            and len(seed) == self.num_envs
            and all(integer(s) for s in seed),
            "explicit per-lane seed list required, no reset_mask",
        )
        self.ready = False
        self.ticks = 0
        self.policy = None
        self.trainer = {}
        self.generators = []
        self._records = []
        o, info = self.env.reset(seed=list(seed))
        for i, (w, s) in enumerate(zip(self.env.envs, seed)):
            with lane(i):
                parts = np.random.SeedSequence([s, i]).spawn(3)
                w.action_space.seed(int(parts[0].generate_state(1)[0]))
                w.observation_space.seed(int(parts[1].generate_state(1)[0]))
                self.generators.append(np.random.default_rng(parts[2]))
                self._records.append(self._begin(i, w, s, 0, None, o[i]))
        self.action_space.seed(int(np.random.SeedSequence(seed).generate_state(1)[0]))
        self.observation_space.seed(
            int(np.random.SeedSequence(seed + [1]).generate_state(1)[0])
        )
        self._obs = o.copy()
        self.ready = True
        return o, info

    def step(self, actions):
        require(
            self.ready and self.env.autoreset_mode == MODE,
            "reset required or unsupported mode",
        )
        a = np.asarray(actions)
        require(a.shape == self.action_space.shape, "batch shape mismatch")
        for i, row in enumerate(a):
            with lane(i):
                validate(row, self.single_action_space)
        pending = self.pending
        self.ready = False
        before = {}
        for i, w in enumerate(self.env.envs):
            with lane(i):
                require(
                    w._elapsed_steps == self.ticks - self._records[i]["offset"],
                    "clock drift",
                )
                if pending[i]:
                    before[i] = pcg(w.np_random)
                elif self.interval and (w._elapsed_steps + 1) % self.interval == 0:
                    before[i] = pack(state(w.unwrapped))
        try:
            o, r, t, c, info = self.env.step(a.copy())
        except Exception as exc:
            raise CheckpointError(
                "native step interrupted; discard partial vector"
            ) from exc
        self.ticks += 1
        for i, (w, d) in enumerate(zip(self.env.envs, self._records)):
            with lane(i):
                if pending[i]:
                    require(
                        r[i] == 0 and not (t[i] or c[i]) and w._elapsed_steps == 0,
                        "reset mismatch",
                    )
                    self._records[i] = self._begin(
                        i, w, d["seed"], d["episode"] + 1, before[i], o[i]
                    )
                elif i in before and not (t[i] or c[i]):
                    # Replace, never accumulate anchors. End transitions always remain in the suffix.
                    d.update(
                        anchor=dict(
                            step=w._elapsed_steps,
                            pre=before[i],
                            action=pack(a[i]),
                            post=mark(w, o[i]),
                        ),
                        log=[],
                    )
                else:
                    d["log"].append(
                        dict(
                            action=pack(a[i]), result=result(w, o[i], r[i], t[i], c[i])
                        )
                    )
        self._obs = o.copy()
        self.ready = True
        return o, r, t, c, info

    def _rng(self, i):
        w = self.env.envs[i]
        return dict(
            environment=w.np_random,
            action=w.action_space.np_random,
            observation=w.observation_space.np_random,
            controller=self.generators[i],
        )

    def _check_rng_independence(self):
        # Saving separate states for shared bit generators would restore them
        # as independent streams, changing the next draws after restart.
        require(
            type(self.generators) is list and len(self.generators) == self.num_envs,
            "invalid controller RNG count",
        )
        seen = {}

        def remember(label, rng):
            require(
                isinstance(rng, np.random.Generator)
                and type(rng.bit_generator) is np.random.PCG64,
                label + ": only PCG64 generators supported",
            )
            key = id(rng.bit_generator)
            require(key not in seen, label + ": RNG aliases " + seen.get(key, ""))
            seen[key] = label

        remember("batch action", self.action_space.np_random)
        remember("batch observation", self.observation_space.np_random)
        for i in range(self.num_envs):
            with lane(i):
                for name, rng in self._rng(i).items():
                    remember(f"lane {i} {name}", rng)

    def save(self, path, *, policy, trainer):
        require(
            self.ready and self.env.autoreset_mode == MODE, "not ready or wrong mode"
        )
        require(
            type(policy) is str
            and 0 < len(policy) <= 512
            and self.policy in (None, policy),
            "invalid policy",
        )
        require(
            type(trainer) is dict and all(type(k) is str and k for k in trainer),
            "expected named arrays",
        )
        self._check_rng_independence()
        arrays = {k: pack(v) for k, v in trainer.items()}
        for v in arrays.values():
            decode(v)
        header = dict(
            schema=SCHEMA,
            mode="NEXT_STEP",
            task=self.task,
            limits=self.limits,
            interval=self.interval,
            runtime=runtime(),
            ticks=self.ticks,
            policy=policy,
            trainer=arrays,
            actions=pcg(self.action_space.np_random),
            observations=pcg(self.observation_space.np_random),
        )
        parts = []
        for i, (w, d) in enumerate(zip(self.env.envs, self._records)):
            with lane(i):
                require(config(w) == self._cfg[i], "configuration changed")
                require(w._elapsed_steps == self.ticks - d["offset"], "clock drift")
                require(
                    pcg(w.np_random) == d["after_reset"],
                    "external environment RNG draw",
                )
                flags = [
                    bool(self.env._terminations[i]),
                    bool(self.env._truncations[i]),
                ]
                require(any(flags) == self.pending[i], "pending flag drift")
                parts.append(
                    dict(
                        d,
                        cfg=self._cfg[i],
                        end=mark(w, self._obs[i]),
                        flags=flags,
                        rng={k: pcg(s) for k, s in self._rng(i).items()},
                    )
                )
        persist(path, seal(header, parts))
        # Lock only after atomic persistence: a failed first write must not
        # change the identity of an otherwise usable live session.
        self.policy = policy

    def _recover(self, i, d):
        v = self.env
        w = v.envs[i]
        e = w.unwrapped
        require(d["cfg"] == self._cfg[i], "model or wrapper mismatch")
        require(
            integer(d["seed"])
            and integer(d["offset"], 0, self.ticks)
            and integer(d["episode"], 0, d["offset"] // 2),
            "invalid episode clock",
        )
        require(
            (d["episode"] == 0) == (d["offset"] == 0) == (d["reset_rng"] is None),
            "reset metadata mismatch",
        )
        o, _ = w.reset(seed=d["seed"])
        if d["episode"]:
            rng_set(w.np_random, d["reset_rng"])
            o, _ = w.reset()
        compare(d["initial"], mark(w, o), "initial")
        require(pcg(w.np_random) == d["after_reset"], "reset RNG drift")
        elapsed = self.ticks - d["offset"]
        require(
            integer(elapsed, 0, self.limits[i]) and type(d["log"]) is list,
            "invalid elapsed",
        )
        start = 0
        anchor = d["anchor"]
        if anchor is not None:
            start = anchor["step"]
            require(
                self.interval
                and integer(start, 1, self.limits[i] - 1)
                and start % self.interval == 0,
                "bad anchor step",
            )
            pre = decode(anchor["pre"], state(e).shape, ("<f8",))
            action = validate(decode(anchor["action"]), e.action_space)
            # Restore one physics transition earlier. Do not read or report a bridge reward.
            mj.mj_setState(e.model, e.data, pre, int(mj.mjtState.mjSTATE_INTEGRATION))
            e.do_simulation(action, e.frame_skip)
            o = e._get_obs()
            w._elapsed_steps = start
            compare(anchor["post"], mark(w, o), "anchor")
        require(start + len(d["log"]) == elapsed, "suffix clock mismatch")
        require(not self.interval or len(d["log"]) <= self.interval, "suffix too long")
        t = c = False
        for j, step in enumerate(d["log"], start + 1):
            require(not (t or c), "action after termination")
            o, r, t, c, _ = w.step(validate(decode(step["action"]), e.action_space))
            compare(step["result"], result(w, o, r, t, c), f"step {j}")
        compare(d["end"], mark(w, o), "boundary")
        require(d["flags"] == [bool(t), bool(c)], "terminal or truncation mismatch")
        require(
            pcg(w.np_random) == d["rng"]["environment"], "unexpected environment RNG"
        )
        sources = self._rng(i)
        require(set(sources) == set(d["rng"]), "incomplete RNG")
        for key, s in sources.items():
            rng_set(s, d["rng"][key])
        v._env_obs[i] = o.copy()
        v._observations[i] = o
        v._terminations[i] = t
        v._truncations[i] = c
        v._autoreset_envs[i] = t or c
        # Native step overwrites its reward buffer. Last reward is not part of this API.
        self._records[i] = {
            k: d[k]
            for k in (
                "index",
                "seed",
                "episode",
                "offset",
                "reset_rng",
                "initial",
                "after_reset",
                "anchor",
                "log",
            )
        }

    @classmethod
    def open(cls, path, *, policy, spec):
        return cls._load(path, policy, spec, False)

    @classmethod
    def _load(cls, path, policy, spec, diagnostic):
        s = None
        try:
            h, lanes = parse(path)
            if not diagnostic:
                require(policy == h["policy"], "policy mismatch")
                require(
                    type(spec) is dict and set(spec) == set(h["trainer"]),
                    "trainer keys mismatch",
                )
            s = cls(h["task"], h["limits"], interval=h["interval"])
            s.reset(seed=[0] * s.num_envs)
            s.ready = False
            s.policy = h["policy"]
            s.ticks = h["ticks"]
            for k, d in h["trainer"].items():
                a = decode(d)
                if not diagnostic:
                    dtype, shape = spec[k]
                    require(
                        a.dtype == np.dtype(dtype) and a.shape == tuple(shape),
                        "trainer schema mismatch " + k,
                    )
                s.trainer[k] = a
            for i, d in enumerate(lanes):
                with lane(i):
                    s._recover(i, d)
            rng_set(s.action_space.np_random, h["actions"])
            rng_set(s.observation_space.np_random, h["observations"])
            s._obs = s.env._observations.copy()
            s.ready = True
            return s
        except Exception as exc:
            if s is not None:
                s.close()
            if isinstance(exc, (CheckpointError, OSError)):
                raise
            raise CheckpointError("invalid sync file: " + str(exc)) from exc


def verify_sync(path):
    with SyncSession._load(path, None, None, True) as s:
        return dict(
            task=s.task,
            ticks=s.ticks,
            interval=s.interval,
            policy=s.policy,
            lanes=s.diagnostics,
        )



def inspect_sync_checkpoint(path):
    """Inspect V4 metadata/checksums without constructing or replaying lanes.

    A runtime mismatch is reported rather than rejected here. This is not
    evidence of a successful physics replay or compatible trainer state.
    """
    try:
        h, lanes = parse(path, check_runtime=False)
        require(type(h["runtime"]) is dict and type(h["trainer"]) is dict,
                "invalid metadata")
        return dict(
            schema=h["schema"],
            mode=h["mode"],
            runtime=h["runtime"],
            runtime_match=h["runtime"] == runtime(),
            task=h["task"],
            ticks=h["ticks"],
            interval=h["interval"],
            policy=h["policy"],
            limits=h["limits"],
            lane_count=len(lanes),
            trainer_keys=sorted(h["trainer"]),
            validation="checksums_only",
        )
    except (CheckpointError, OSError):
        raise
    except (KeyError, TypeError, ValueError, IndexError, OverflowError, AttributeError) as exc:
        raise CheckpointError("invalid sync metadata") from exc
