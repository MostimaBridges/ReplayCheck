import unittest
import tempfile
from pathlib import Path
import subprocess
import sys
import json
import gymnasium as gym
import numpy as np
from replaycheck import Recorder, restore, inspect_checkpoint, CheckpointError
from replaycheck.core import TASKS, read_json, pack, unpack, envelope
from unittest.mock import patch

SPEC = {"w": ("float64", (2,))}


def create(task="Swimmer-v5", n=9, **kwargs):
    return gym.make(task, max_episode_steps=n, **kwargs)


class Public(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "s.rc"
        self.rng = np.random.default_rng(25)

    def make(self, *args, **kwargs):
        return self.enterContext(create(*args, **kwargs))

    def fixture(self, task="Swimmer-v5", **kwargs):
        w = Recorder(self.make(task, **kwargs))
        w.action_space.seed(24)
        w.reset(seed=3)
        for _ in range(2):
            w.step(np.zeros(w.action_space.shape, np.float32))
        self.save(w)
        return w

    def save(self, w):
        return w.save(self.path, policy="demo", trainer={"w": np.ones(2)}, rng=self.rng)

    def resume(self, **kwargs):
        return restore(self.path, self.make(**kwargs), policy="demo", spec=SPEC)

    def test_every_supported_task(self):
        for task in sorted(TASKS):
            with self.subTest(task=task):
                w = self.fixture(task)
                r = self.resume(task=task)
                np.testing.assert_array_equal(r.observation, w.observation)
                a = w.action_space.sample()
                u, v = w.step(a), r.env.step(a)
                self.assertEqual(u[0].tobytes(), v[0].tobytes())
                self.assertEqual(u[1:4], v[1:4])
                self.path.unlink()

    def test_rng_continuation(self):
        w = self.fixture()
        self.path.unlink()
        for s in [
            self.rng,
            w.np_random,
            w.action_space.np_random,
            w.observation_space.np_random,
        ]:
            s.integers(10, dtype=np.int32)
        self.save(w)
        r = self.resume()
        for a, b in [
            (self.rng, r.rng),
            (w.np_random, r.env.np_random),
            (w.action_space.np_random, r.env.action_space.np_random),
            (w.observation_space.np_random, r.env.observation_space.np_random),
        ]:
            np.testing.assert_array_equal(
                a.integers(10, size=20, dtype=np.int32),
                b.integers(10, size=20, dtype=np.int32),
            )

    def test_clock_and_double_restart(self):
        self.fixture()
        r = self.resume()
        self.path.unlink()
        r.env.step(r.env.action_space.sample())
        self.save(r.env)
        w = self.resume().env
        for k in range(4, 10):
            _, _, term, cut, _ = w.step(np.zeros(2))
            self.assertFalse(term)
            self.assertEqual(cut, k == 9)
        with self.assertRaises(CheckpointError):
            self.save(w)
        with self.assertRaises(CheckpointError):
            w.step(np.zeros(2))

    def test_model_mutation(self):
        w = self.fixture()
        w.unwrapped.model.opt.gravity[2] *= 0.8
        with self.assertRaisesRegex(CheckpointError, "configuration changed"):
            self.save(w)

    def test_reward_config(self):
        self.fixture("Ant-v5")
        with self.assertRaisesRegex(CheckpointError, "parameters"):
            self.resume(task="Ant-v5", forward_reward_weight=1.9)

    def test_bad_action(self):
        w = Recorder(self.make())
        w.reset(seed=33)
        for a in [np.ones(2) * 2, np.array([np.nan, 1]), np.zeros(3), np.array([1, 2])]:
            with self.assertRaises(CheckpointError):
                w.step(a)
        self.assertEqual(len(w.log), 0)

    def test_recorded_action_copy(self):
        w = Recorder(self.make())
        w.reset(seed=9)
        a = np.zeros(2)
        w.step(a)
        a[:] = 0.9
        self.save(w)
        self.assertEqual(self.resume().env.log, w.log)

    def test_unsupported(self):
        with self.assertRaisesRegex(CheckpointError, "wrapper"):
            Recorder(gym.wrappers.RecordEpisodeStatistics(self.make()))
        with self.assertRaisesRegex(CheckpointError, "reset"):
            Recorder(self.make()).reset()
        with self.assertRaisesRegex(CheckpointError, "task"):
            Recorder(self.enterContext(gym.make("CartPole-v1")))

    def test_dtype(self):
        self.fixture()
        with self.assertRaisesRegex(CheckpointError, "trainer schema"):
            restore(self.path, self.make(), policy="demo", spec={"w": ("f4", (2,))})

    def test_bad_rng(self):
        w = self.fixture()
        self.rng = np.random.Generator(np.random.MT19937(1))
        with self.assertRaisesRegex(CheckpointError, "PCG64"):
            self.save(w)

    def test_noclobber(self):
        w = self.fixture()
        b = self.path.read_bytes()
        with self.assertRaises(FileExistsError):
            self.save(w)
        self.assertEqual(b, self.path.read_bytes())
        self.path.write_bytes(b[:100])
        with self.assertRaises(CheckpointError):
            inspect_checkpoint(self.path)

    def test_reject_ambiguous_single_episode_json(self):
        self.fixture()
        original = self.path.read_bytes()
        extra = json.loads(original)
        extra["unknown"] = True
        for blob in [
            b'{"body":null,' + original[1:],
            json.dumps(extra).encode(),
            b"[]",
            b"[" * 1200 + b"]" * 1200,
            b"\xff",
        ]:
            self.path.write_bytes(blob)
            with self.subTest(blob=blob[:60]), self.assertRaises(CheckpointError):
                inspect_checkpoint(self.path)
        self.path.write_bytes(original)
        self.assertEqual(inspect_checkpoint(self.path)["steps"], 2)

    def test_inspect_rejects_checksummed_malformed_metadata(self):
        self.fixture()
        original = self.path.read_bytes()
        body = json.loads(original)["body"]
        corruptions = [
            ("steps", "xx"),
            ("steps", [None, None]),
            ("steps", []),
            ("trainer", "w"),
            ("trainer", {}),
            ("trainer", {"": body["trainer"]["w"]}),
            ("seed", True),
            ("seed", -1),
            ("policy", []),
            ("policy", " "),
            ("runtime", []),
            ("runtime", dict(body["runtime"], gym=None)),
            ("config", "Swimmer-v5"),
            ("config", dict(body["config"], limit=True)),
            ("config", dict(body["config"], limit=2)),
            ("boundary", dict(body["boundary"], elapsed=True)),
            ("boundary", dict(body["boundary"], elapsed=1)),
            ("boundary", []),
        ]
        for key, value in corruptions:
            with self.subTest(key=key, value=value):
                self.path.write_bytes(envelope(dict(body, **{key: value})))
                with self.assertRaises(CheckpointError):
                    inspect_checkpoint(self.path)
        exe = Path(sys.executable).with_name("replaycheck")
        self.path.write_bytes(envelope(dict(body, steps="xx")))
        result = subprocess.run([exe, self.path], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("invalid steps metadata", result.stderr)
        self.assertEqual(result.stdout, "")
        self.path.write_bytes(original)
        self.assertEqual(inspect_checkpoint(self.path)["steps"], 2)

    def test_read_limit(self):
        self.path.write_bytes(b'{"x":123456789}')
        with patch("replaycheck.core.LIMIT", 8):
            with self.assertRaisesRegex(CheckpointError, "length"):
                read_json(self.path)

    def test_array_roundtrip_and_malformed_metadata(self):
        for x in [np.array(3, dtype="i8"), np.empty((2, 0)), np.arange(6, dtype="f4").reshape(2, 3)]:
            np.testing.assert_array_equal(unpack(pack(x)), x)
        good = pack(np.ones(2))
        invalid = [
            dict(good, shape=[-1]),
            dict(good, shape=[True, 2]),
            dict(good, shape=[2**50]),
            dict(good, shape=[65536, 65536]),
            dict(good, dtype="O"),
            dict(good, dtype="float64"),
            dict(good, data="A"),
            dict(good, data=good["data"] + "AAAA"),
            dict(good, data="!" * len(good["data"])),
            dict(good, unexpected=True),
            [],
        ]
        for bad in invalid:
            with self.subTest(bad=bad), self.assertRaises(CheckpointError):
                unpack(bad)
        damaged = pack(np.ones(1))
        import base64
        damaged["data"] = base64.b64encode(np.array([np.nan], dtype="f8").tobytes()).decode()
        with self.assertRaises(CheckpointError):
            unpack(damaged)

    def test_installed_cli(self):
        self.fixture()
        exe = Path(sys.executable).with_name("replaycheck")
        r = subprocess.run([exe, self.path], capture_output=True, check=True)
        self.assertEqual(json.loads(r.stdout)["steps"], 2)

    def test_pure_resume_child(self):
        self.fixture()
        code = """import gymnasium as gym
from replaycheck import restore
import sys
with gym.make('Swimmer-v5',max_episode_steps=9) as w:
 r=restore(sys.argv[1],w,policy='demo',spec={'w':('f8',(2,))})
 print(r.digest)
"""
        child = subprocess.run(
            [sys.executable, "-I", "-c", code, self.path],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(child.stdout.strip(), inspect_checkpoint(self.path)["digest"])
