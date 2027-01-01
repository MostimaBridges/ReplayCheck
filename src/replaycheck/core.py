"""Schema 3.0. Trusted local files only. No pickle or dynamic imports from input."""

import base64
import hashlib
import json
import math
import os
import platform
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
from gymnasium.wrappers import TimeLimit, OrderEnforcing, PassiveEnvChecker
import mujoco as mj
import numpy as np

SCHEMA = "replaycheck/3.0"
TASKS = {
    x + "-v5"
    for x in "Ant Humanoid HumanoidStandup Reacher Pusher HalfCheetah Walker2d Swimmer Hopper InvertedPendulum InvertedDoublePendulum".split()
}
LIMIT = 64 * 1024**2


class CheckpointError(ValueError):
    """A checkpoint could not be reliably created or restored."""


def require(ok, why):
    if not ok:
        raise CheckpointError(why)


def canonical(value):
    return json.dumps(
        value, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def digest(b):
    return hashlib.sha256(b).hexdigest()


def pack(a):
    a = np.asarray(a)
    require(
        a.dtype.kind in "biuf" and np.isfinite(a).all(), "array must be finite numeric"
    )
    return dict(
        dtype=a.dtype.str,
        shape=list(a.shape),
        data=base64.b64encode(a.tobytes()).decode(),
    )


def unpack(d):
    """Decode a canonical numeric array without trusting its declared shape."""
    try:
        require(type(d) is dict and set(d) == {"dtype", "shape", "data"},
                "invalid array metadata")
        require(type(d["dtype"]) is str, "invalid dtype")
        t = np.dtype(d["dtype"])
        require(t.kind in "biuf" and t.str == d["dtype"], "unsupported dtype")
        dims = d["shape"]
        require(type(dims) is list and len(dims) <= 64
                and all(type(n) is int and 0 <= n <= LIMIT for n in dims),
                "invalid array dimensions")
        size = math.prod(dims) * t.itemsize
        require(size <= LIMIT, "array exceeds size limit")
        data = d["data"]
        require(type(data) is str and len(data) == 4 * ((size + 2) // 3),
                "encoded array size mismatch")
        raw = base64.b64decode(data, validate=True)
        require(len(raw) == size, "array byte count mismatch")
        a = np.frombuffer(raw, dtype=t).reshape(dims).copy()
        require(pack(a) == d, "noncanonical array")
        return a
    except CheckpointError:
        raise
    except (ValueError, TypeError, OverflowError) as err:
        raise CheckpointError("invalid numeric array") from err


def signature(a):
    a = np.asarray(a)
    require(a.dtype.kind in "biuf" and np.isfinite(a).all(), "nonfinite trace")
    return digest(canonical([a.dtype.str, a.shape]) + a.tobytes())


def runtime():
    return dict(
        python=platform.python_version(),
        machine=platform.machine(),
        system=platform.system(),
        endian=sys.byteorder,
        gym=gym.__version__,
        numpy=np.__version__,
        mujoco=mj.__version__,
    )


def model_id(e):
    data = np.zeros(mj.mj_sizeModel(e.model), dtype=np.uint8)
    mj.mj_saveModel(e.model, buffer=data)
    return digest(data.tobytes())


def config(env):
    e = env.unwrapped
    require(e.spec is not None and e.spec.id in TASKS, "unsupported task")
    entry = gym.spec(e.spec.id).entry_point
    require(
        entry == type(e).__module__ + ":" + type(e).__name__
        and entry.startswith("gymnasium.envs.mujoco."),
        "unsupported base class",
    )
    require(e.render_mode is None, "render state unsupported")
    for key in dir(mj):
        if key.startswith("get_mjcb_"):
            require(getattr(mj, key)() is None, "unsupported callback " + key)
    require(not e.model.nplugin, "plugin state unsupported")
    chain = []
    obj = env
    while isinstance(obj, gym.Wrapper):
        require(
            type(obj) in (TimeLimit, OrderEnforcing, PassiveEnvChecker),
            "unsupported wrapper " + type(obj).__name__,
        )
        chain.append(type(obj).__name__)
        obj = obj.env
    require(
        chain
        in (
            ["TimeLimit", "OrderEnforcing"],
            ["TimeLimit", "OrderEnforcing", "PassiveEnvChecker"],
        ),
        "expected stock TimeLimit chain",
    )
    # Capture live task parameters in addition to the compiled physics model.
    settings = {
        k: repr(v)
        for k, v in vars(e).items()
        if k.startswith("_")
        and not k.startswith(("_np_random", "_ezpickle"))
        and isinstance(v, (int, float, bool, str, tuple, np.number))
    }
    return dict(
        task=e.spec.id,
        wrappers=chain,
        limit=env._max_episode_steps,
        model=model_id(e),
        frame_skip=e.frame_skip,
        parameters=settings,
        action_bounds=[signature(e.action_space.low), signature(e.action_space.high)],
        task_code=digest(Path(sys.modules[type(e).__module__].__file__).read_bytes()),
    )


def state(e):
    flag = int(mj.mjtState.mjSTATE_INTEGRATION)
    a = np.empty(mj.mj_stateSize(e.model, flag))
    mj.mj_getState(e.model, e.data, a, flag)
    return a


def boundary(env):
    e = env.unwrapped
    return dict(
        integration=pack(state(e)),
        xpos=signature(e.data.xpos),
        xipos=signature(e.data.xipos),
        elapsed=env._elapsed_steps,
        has_reset=env.env._has_reset,
    )


def random_sources(env, rng):
    sources = dict(
        env=env.unwrapped.np_random,
        action=env.action_space.np_random,
        observation=env.observation_space.np_random,
        trainer=rng,
    )
    require(
        len({id(s.bit_generator) for s in sources.values()}) == len(sources),
        "RNGs must be independent",
    )
    require(
        all(type(s.bit_generator) is np.random.PCG64 for s in sources.values()),
        "only independent PCG64 generators supported",
    )
    return sources


def envelope(body):
    checks = {k: digest(canonical(v)) for k, v in body.items()}
    return canonical(dict(body=body, checks=checks, root=digest(canonical(checks))))


def unique_json_object(items):
    """Reject ambiguous objects rather than silently accepting the last key."""
    obj = dict(items)
    require(len(obj) == len(items), "duplicate JSON key")
    return obj


def read_json(path):
    """Read at most LIMIT + 1 bytes even if the file changes after opening."""
    with Path(path).open("rb") as f:
        blob = f.read(LIMIT + 1)
    require(0 < len(blob) <= LIMIT, "invalid checkpoint length")
    try:
        value = json.loads(blob, object_pairs_hook=unique_json_object)
        require(type(value) is dict, "expected checkpoint object")
        return value
    except CheckpointError:
        raise
    except (ValueError, UnicodeError, RecursionError) as err:
        raise CheckpointError("invalid checkpoint JSON") from err


def read(path):
    try:
        v = read_json(path)
        require(set(v) == {"body", "checks", "root"}, "invalid checkpoint envelope")
        b = v["body"]
        require(type(b) is dict and type(v["checks"]) is dict, "invalid sections")
        required = {
            "schema",
            "runtime",
            "config",
            "seed",
            "initial",
            "steps",
            "boundary",
            "rng",
            "policy",
            "trainer",
        }
        require(
            set(b) == required and set(v["checks"]) == required,
            "missing/unknown checkpoint section",
        )
        for k, x in b.items():
            require(digest(canonical(x)) == v["checks"][k], "damaged section " + k)
        require(
            v["root"] == digest(canonical(v["checks"])), "invalid manifest checksum"
        )
        require(b["schema"] == SCHEMA, "unsupported schema")
        return b
    except CheckpointError:
        raise
    except (TypeError, KeyError, ValueError, OverflowError, AttributeError) as err:
        raise CheckpointError("invalid checkpoint") from err


def inspect_checkpoint(path):
    """Check envelope and displayed metadata, without replay or array decoding."""
    b = read(path)
    r = b["runtime"]
    require(
        type(r) is dict
        and set(r) == {"python", "machine", "system", "endian", "gym", "numpy", "mujoco"}
        and all(type(v) is str for v in r.values()),
        "invalid runtime metadata",
    )
    require(type(b["seed"]) is int and b["seed"] >= 0, "invalid seed metadata")
    require(type(b["policy"]) is str and b["policy"].strip(), "invalid policy metadata")
    steps = b["steps"]
    require(
        type(steps) is list and steps and all(type(step) is dict for step in steps),
        "invalid steps metadata",
    )
    cfg = b["config"]
    require(
        type(cfg) is dict
        and type(cfg.get("task")) is str
        and cfg["task"] in TASKS
        and type(cfg.get("limit")) is int
        and len(steps) < cfg["limit"],
        "invalid configuration metadata",
    )
    trainer = b["trainer"]
    require(
        type(trainer) is dict and trainer and all(type(k) is str and k for k in trainer),
        "invalid trainer metadata",
    )
    end = b["boundary"]
    require(
        type(end) is dict
        and type(end.get("elapsed")) is int
        and end["elapsed"] == len(steps),
        "invalid elapsed metadata",
    )
    return dict(
        schema=b["schema"],
        runtime=b["runtime"],
        config=b["config"],
        seed=b["seed"],
        steps=len(b["steps"]),
        policy=b["policy"],
        trainer=list(b["trainer"]),
        elapsed=b["boundary"]["elapsed"],
        digest=digest(canonical(b)),
    )


def persist(path, blob):
    require(len(blob) <= LIMIT, "checkpoint exceeds 64 MiB")
    p = Path(path)
    with tempfile.NamedTemporaryFile(dir=p.parent, delete=False) as fp:
        tmp = Path(fp.name)
        try:
            fp.write(blob)
            fp.flush()
            os.fsync(fp.fileno())
            fp.close()
            os.link(tmp, p)  # Atomic no-clobber on a filesystem supporting hard links.
        finally:
            tmp.unlink(missing_ok=True)


class Recorder(gym.Wrapper):
    """Wrap an existing stock Gymnasium environment before reset."""

    def __init__(self, env):
        super().__init__(env)
        self.cfg = config(env)
        self.live = False
        self.log = []

    def reset(self, *, seed=None, options=None):
        require(
            type(seed) is int and seed >= 0 and options is None,
            "reset requires explicit nonnegative seed and no options",
        )
        self.live = False
        obs, info = self.env.reset(seed=seed)
        self.seed_value = seed
        self.log = []
        self.initial = signature(obs)
        self.observation = obs.copy()
        self.live = True
        return obs, info

    def step(self, action):
        require(self.live, "reset required or episode ended")
        a = np.asarray(action)
        require(
            a.dtype in (np.dtype("f"), np.dtype("d"))
            and a.shape == self.action_space.shape
            and np.isfinite(a).all(),
            "invalid action dtype, shape or value",
        )
        require(
            (a <= self.action_space.high).all() and (a >= self.action_space.low).all(),
            "action outside bounds",
        )
        self.live = False
        obs, r, t, c, info = self.env.step(a.copy())
        e = self.unwrapped
        self.log.append(
            dict(
                action=pack(a),
                obs=signature(obs),
                qpos=signature(e.data.qpos),
                qvel=signature(e.data.qvel),
                reward=signature(float(r)),
                terminated=bool(t),
                truncated=bool(c),
            )
        )
        self.observation = obs.copy()
        self.live = not (t or c)
        return obs, r, t, c, info

    def save(self, path, *, policy, trainer, rng):
        """Save one live episode. trainer is a flat dictionary of numeric state arrays."""
        require(self.live and self.log, "save after a nonterminal step")
        require(
            self.cfg == config(self.env),
            "model or configuration changed during episode",
        )
        require(self.env._elapsed_steps == len(self.log), "TimeLimit elapsed mismatch")
        require(
            isinstance(policy, str)
            and policy.strip()
            and isinstance(trainer, dict)
            and trainer
            and all(isinstance(k, str) and k for k in trainer),
            "policy ID and named trainer state required",
        )
        require(
            isinstance(rng, np.random.Generator), "pass a dedicated NumPy generator"
        )
        b = dict(
            schema=SCHEMA,
            runtime=runtime(),
            config=self.cfg,
            seed=self.seed_value,
            initial=self.initial,
            steps=self.log,
            boundary=boundary(self.env),
            rng={
                k: s.bit_generator.state
                for k, s in random_sources(self.env, rng).items()
            },
            policy=policy,
            trainer={k: pack(a) for k, a in trainer.items()},
        )
        persist(path, envelope(b))
        return digest(canonical(b))


@dataclass
class Restart:
    env: Recorder
    observation: np.ndarray
    trainer: dict
    rng: np.random.Generator
    digest: str


def restore(path, env, *, policy, spec):
    """Reset and replay into a fresh caller-supplied environment. Discard env on failure.
    spec maps every trainer key to (dtype, shape), supplied by the caller.
    """
    try:
        b = read(path)
        require(b["runtime"] == runtime(), "runtime mismatch")
        require(b["policy"] == policy, "policy identity mismatch")
        require(spec and set(spec) == set(b["trainer"]), "trainer keys mismatch")
        trainer = {}
        for k, (dtype, shape) in spec.items():
            a = unpack(b["trainer"][k])
            require(
                a.shape == tuple(shape) and a.dtype == np.dtype(dtype),
                "trainer schema mismatch " + k,
            )
            trainer[k] = a
        rec = Recorder(env)
        for key, value in rec.cfg.items():
            require(b["config"].get(key) == value, "environment mismatch " + key)
        require(rec.cfg == b["config"], "extra configuration")
        require(0 < len(b["steps"]) < rec.cfg["limit"], "invalid episode length")
        require(
            b["boundary"].get("elapsed") == len(b["steps"]),
            "missing or incorrect TimeLimit elapsed",
        )
        rec.reset(seed=b["seed"])
        require(rec.initial == b["initial"], "reset observation mismatch")
        for i, expected in enumerate(b["steps"], 1):
            rec.step(unpack(expected["action"]))
            actual = rec.log[-1]
            for k, x in actual.items():
                require(expected.get(k) == x, f"prefix mismatch step={i} field={k}")
            require(actual == expected and rec.live, f"invalid live step {i}")
        end = boundary(env)
        for k, x in end.items():
            require(b["boundary"].get(k) == x, "boundary mismatch " + k)
        require(end == b["boundary"], "invalid boundary")
        rng = np.random.default_rng(0)
        sources = random_sources(env, rng)
        require(set(b["rng"]) == set(sources), "missing or unknown RNG")
        for k, s in sources.items():
            s.bit_generator.state = b["rng"][k]
            require(s.bit_generator.state == b["rng"][k], "invalid RNG " + k)
        return Restart(rec, rec.observation.copy(), trainer, rng, digest(canonical(b)))
    except CheckpointError:
        raise
    except (
        KeyError,
        ValueError,
        TypeError,
        IndexError,
        OverflowError,
        AttributeError,
    ) as err:
        raise CheckpointError(
            "malformed checkpoint or incompatible environment"
        ) from err
