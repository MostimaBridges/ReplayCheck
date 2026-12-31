import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import gymnasium as gym
from replaycheck import CheckpointError, SyncSession, verify_sync, inspect_sync_checkpoint
from replaycheck.sync import TASKS, seal


class SyncTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "demo.rc"

    def make(self, task="Swimmer-v5", limits=(3, 9), interval=2):
        w = self.enterContext(SyncSession(task, limits, interval=interval))
        w.reset(seed=[33 + i for i in range(len(limits))])
        return w

    def save(self, w):
        w.save(self.path, policy="demo", trainer={"k": np.int64(w.ticks)})

    def resume(self):
        return self.enterContext(
            SyncSession.open(self.path, policy="demo", spec={"k": ("i8", ())})
        )

    def test_native_anchor_and_next_reward(self):
        for task in TASKS:
            for interval in (None, 1, 3, 4):
                with self.subTest(task=task, interval=interval):
                    with SyncSession(task, [3, 19], interval=interval) as w:
                        v = gym.vector.SyncVectorEnv(
                            [
                                lambda m=m: gym.make(
                                    task, max_episode_steps=m, disable_env_checker=True
                                )
                                for m in (3, 19)
                            ]
                        )
                        self.addCleanup(v.close)
                        v.reset(seed=[9, 47])
                        w.reset(seed=[9, 47])
                        rng = np.random.default_rng(3)
                        for _ in range(3):
                            a = rng.uniform(-0.2, 0.2, w.action_space.shape).astype("f")
                            w.step(a)
                            v.step(a)
                        self.save(w)
                        r = self.resume()
                        self.assertEqual(w.diagnostics, r.diagnostics)
                        if interval in (1, 3):
                            self.assertEqual(r.diagnostics[1]["anchor"], 3)
                        self.assertTrue(r.pending[0])
                        for _ in range(23):
                            a = rng.uniform(-0.2, 0.2, w.action_space.shape).astype("f")
                            for x, y in zip(v.step(a)[:4], r.step(a)[:4]):
                                self.assertEqual(x.tobytes(), y.tobytes())
                        self.path.unlink()

    def test_multi_restart(self):
        s = self.make()
        ref = self.make()
        for j in range(27):
            x = ref.action_space.sample()
            y = s.action_space.sample()
            self.assertEqual(x.tobytes(), y.tobytes())
            for a, b in zip(ref.step(x)[:4], s.step(y)[:4]):
                self.assertEqual(a.tobytes(), b.tobytes())
            if j in (2, 3, 7, 8, 9, 12, 22):
                self.save(s)
                s = self.resume()
                self.assertEqual(j + 1, int(s.trainer["k"]))
                self.path.unlink()

    def test_zero_and_rng(self):
        s = self.make()
        for g in s.generators:
            g.integers(10, dtype=np.int32)
        self.save(s)
        r = self.resume()
        for x, y in zip(s.generators, r.generators):
            np.testing.assert_array_equal(
                x.integers(10, size=20, dtype=np.int32),
                y.integers(10, size=20, dtype=np.int32),
            )
        for a, b in zip(s.env.envs, r.env.envs):
            np.testing.assert_array_equal(
                a.action_space.sample(), b.action_space.sample()
            )
            np.testing.assert_array_equal(
                a.observation_space.sample(), b.observation_space.sample()
            )

    def test_prevalidate_before_step(self):
        w = self.make()
        for x in [np.nan, np.inf, 5]:
            a = np.zeros((2, 2))
            a[1, 0] = x
            with self.assertRaisesRegex(CheckpointError, "lane 1"):
                w.step(a)
        self.assertEqual([d["elapsed"] for d in w.diagnostics], [0, 0])

    def test_interrupted_step_cannot_save(self):
        w = self.make()
        with patch.object(w.env.envs[1], "step", side_effect=RuntimeError("failure")):
            with self.assertRaisesRegex(CheckpointError, "interrupted"):
                w.step(np.zeros((2, 2)))
        with self.assertRaises(CheckpointError):
            self.save(w)

    def test_reject_unsupported(self):
        for task, limits, period in [
            ("CartPole-v1", [3], 1),
            ("Swimmer-v5", [], 2),
            ("Swimmer-v5", [3], 0),
        ]:
            with self.assertRaises(CheckpointError):
                SyncSession(task, limits, interval=period)
        w = self.make()
        with self.assertRaises(CheckpointError):
            w.reset(seed=[3, 4], options={"reset_mask": [True, False]})
        w.env.autoreset_mode = gym.vector.AutoresetMode.SAME_STEP
        with self.assertRaises(CheckpointError):
            self.save(w)

    def test_reject_aliased_random_generators_before_save(self):
        mutations = {
            "shared controller": lambda w: w.generators.__setitem__(1, w.generators[0]),
            "shared bit generator": lambda w: w.generators.__setitem__(
                1, np.random.Generator(w.generators[0].bit_generator)
            ),
            "shared batch action": lambda w: w.generators.__setitem__(
                0, w.action_space.np_random
            ),
            "shared lane environment": lambda w: w.generators.__setitem__(
                0, w.env.envs[0].np_random
            ),
            "shared batch spaces": lambda w: setattr(
                w.observation_space, "_np_random", w.action_space.np_random
            ),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                w = self.make()
                mutate(w)
                with self.assertRaisesRegex(CheckpointError, "RNG aliases"):
                    self.save(w)
                self.assertFalse(self.path.exists())
                self.assertTrue(w.ready)

    def test_equal_states_in_independent_generators_are_supported(self):
        w = self.make()
        # Equal initial generator states are legal, shared identity is not.
        w.generators[1].bit_generator.state = w.generators[0].bit_generator.state
        self.save(w)
        r = self.resume()
        for i, count in enumerate((3, 8)):
            np.testing.assert_array_equal(
                w.generators[i].random(count), r.generators[i].random(count)
            )

    def test_no_external_draw(self):
        w = self.make()
        w.env.envs[1].np_random.random()
        with self.assertRaisesRegex(CheckpointError, "lane 1"):
            self.save(w)

    def test_corruption(self):
        w = self.make()
        self.save(w)
        x = json.loads(self.path.read_bytes())
        x["lanes"][1]["flags"] = [True, False]
        self.path.write_text(json.dumps(x))
        with self.assertRaisesRegex(CheckpointError, "lane 1: checksum"):
            verify_sync(self.path)

    def test_bad_inputs(self):
        for blob in [b"", b"[]", b'{"a":0,"a":1}', b'{"header":']:
            self.path.write_bytes(blob)
            with self.assertRaises(CheckpointError):
                verify_sync(self.path)

    def test_cli(self):
        w = self.make()
        self.save(w)
        exe = Path(sys.executable).with_name("replaycheck")
        p = subprocess.run([exe, "--sync", self.path], text=True, capture_output=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout)["ticks"], 0)
        self.path.write_text("{}")
        self.assertEqual(
            subprocess.run([exe, "--sync", self.path], capture_output=True).returncode,
            2,
        )

    def test_metadata_inspection_without_replay(self):
        w = self.make()
        self.save(w)
        with patch.object(SyncSession, "_load", side_effect=AssertionError("replay called")):
            details = inspect_sync_checkpoint(self.path)
        self.assertEqual(details["validation"], "checksums_only")
        self.assertTrue(details["runtime_match"])
        self.assertEqual(details["limits"], [3, 9])
        self.assertEqual(details["trainer_keys"], ["k"])
        x = json.loads(self.path.read_bytes())
        x["header"]["runtime"]["python"] = "different"
        self.path.write_bytes(seal(x["header"], x["lanes"]))
        self.assertFalse(inspect_sync_checkpoint(self.path)["runtime_match"])
        with self.assertRaisesRegex(CheckpointError, "runtime mismatch"):
            verify_sync(self.path)
        exe = Path(sys.executable).with_name("replaycheck")
        r = subprocess.run([exe, "--inspect-sync", self.path], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse(json.loads(r.stdout)["runtime_match"])
        # Checksum corruption cannot be accepted even in metadata-only mode.
        x = json.loads(self.path.read_bytes())
        x["lanes"][0]["seed"] += 1
        self.path.write_text(json.dumps(x))
        with self.assertRaisesRegex(CheckpointError, "checksum"):
            inspect_sync_checkpoint(self.path)

    def test_policy_locks_after_successful_save_until_reset(self):
        w = self.make()
        # A failed first write must leave the session uncommitted.
        occupied = self.root / "occupied.rc"
        occupied.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            w.save(occupied, policy="first-attempt", trainer={})
        self.assertIsNone(w.policy)
        self.assertEqual(occupied.read_bytes(), b"existing")

        w.save(self.path, policy="demo", trainer={})
        self.assertEqual(w.policy, "demo")
        again = self.root / "again.rc"
        w.save(again, policy="demo", trainer={})
        rejected = self.root / "relabelled.rc"
        with self.assertRaisesRegex(CheckpointError, "policy"):
            w.save(rejected, policy="different", trainer={})
        self.assertFalse(rejected.exists())
        self.assertEqual(inspect_sync_checkpoint(self.path)["policy"], "demo")
        self.assertEqual(inspect_sync_checkpoint(again)["policy"], "demo")

        w.reset(seed=[3, 4])
        self.assertIsNone(w.policy)
        w.save(rejected, policy="different", trainer={})
        self.assertEqual(inspect_sync_checkpoint(rejected)["policy"], "different")

    def test_require_schema(self):
        w = self.make()
        self.save(w)
        with self.assertRaises(FileExistsError):
            self.save(w)
        for policy, spec in [("other", {}), ("demo", {}), ("demo", {"k": ("f8", ())})]:
            with self.assertRaises(CheckpointError):
                SyncSession.open(self.path, policy=policy, spec=spec)
