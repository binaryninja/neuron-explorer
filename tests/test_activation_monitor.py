import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "explorer"))

from activation_monitor import ActivationSequenceMonitor, validate_monitor_spec  # noqa: E402


class ActivationSequenceMonitorTests(unittest.TestCase):
    def make(self, steps, batch=1, gap=0):
        return ActivationSequenceMonitor({"steps": steps, "max_gap": gap}, batch, "cpu", 3, 4)

    def feed(self, monitor, rows, token=1, position=0):
        """rows is [batch][layer][neuron]."""
        for layer in monitor.by_layer:
            h = torch.tensor([[rows[r][layer]] for r in range(monitor.batch_size)], dtype=torch.float32)
            monitor.observe(layer, h)
        monitor.advance([token] * monitor.batch_size, [position] * monitor.batch_size, [f"t{token}"] * monitor.batch_size)
        return monitor.flush()

    def test_contiguous_signed_sequence_and_values(self):
        mon = self.make([
            {"layer": 0, "n": 1, "sign": "+", "threshold": 1.0},
            {"layer": 2, "n": 3, "sign": "-", "threshold": 2.0},
        ], batch=2)
        blank = [[0.0] * 4 for _ in range(3)]
        a = [[*x] for x in blank]; a[0][1] = 1.5
        b = [[*x] for x in blank]
        self.assertEqual(self.feed(mon, [a, b], token=11, position=0), [])
        a = [[*x] for x in blank]; a[2][3] = -3.25
        b = [[*x] for x in blank]; b[0][1] = 1.25
        events = self.feed(mon, [a, b], token=12, position=1)
        self.assertEqual(events, [{"row": 0, "position": 1, "token_id": 12, "token": "t12",
                                   "values": [1.5, -3.25]}])
        self.assertEqual(mon.state.tolist(), [0, 1])

    def test_gap_allows_one_miss_then_expires(self):
        steps = [{"layer": 0, "n": 0, "sign": "+", "threshold": 1},
                 {"layer": 0, "n": 1, "sign": "+", "threshold": 2}]
        mon = self.make(steps, gap=1)
        def row(n0=0, n1=0):
            return [[[n0, n1, 0, 0], [0] * 4, [0] * 4][i] for i in range(3)]
        self.feed(mon, [row(n0=2)], position=0)
        self.feed(mon, [row()], position=1)
        events = self.feed(mon, [row(n1=3)], position=2)
        self.assertEqual(len(events), 1)

        mon = self.make(steps, gap=1)
        self.feed(mon, [row(n0=2)], position=0)
        self.feed(mon, [row()], position=1)
        self.feed(mon, [row()], position=2)
        self.assertEqual(self.feed(mon, [row(n1=3)], position=3), [])

    def test_failed_suffix_can_restart_from_first_step(self):
        steps = [{"layer": 0, "n": 0, "sign": "+", "threshold": 1},
                 {"layer": 0, "n": 1, "sign": "+", "threshold": 1}]
        mon = self.make(steps)
        def row(n0=0, n1=0):
            return [[[n0, n1, 0, 0], [0] * 4, [0] * 4][i] for i in range(3)]
        self.feed(mon, [row(n0=2)], position=0)
        self.feed(mon, [row(n0=3)], position=1)  # second step misses; same token restarts step 1
        events = self.feed(mon, [row(n1=4)], position=2)
        self.assertEqual(events[0]["values"], [3.0, 4.0])

    def test_only_expected_and_restart_steps_are_observed(self):
        mon = self.make([
            {"layer": 0, "n": 0, "sign": "+", "threshold": 1},
            {"layer": 1, "n": 1, "sign": "+", "threshold": 1},
            {"layer": 2, "n": 2, "sign": "+", "threshold": 1},
        ])
        self.assertEqual(set(mon.by_layer), {0})
        rows = [[0.0] * 4 for _ in range(3)]; rows[0][0] = 2
        self.feed(mon, [rows], position=0)
        self.assertEqual(set(mon.by_layer), {0, 1})
        rows = [[0.0] * 4 for _ in range(3)]; rows[1][1] = 2
        self.feed(mon, [rows], position=1)
        self.assertEqual(set(mon.by_layer), {0, 2})

    def test_inactive_rows_do_not_advance(self):
        mon = self.make([{"layer": 0, "n": 0, "sign": "+", "threshold": 1}], batch=2)
        mon.set_active([True, False])
        row = [[[2, 0, 0, 0], [0] * 4, [0] * 4] for _ in range(2)]
        events = self.feed(mon, row)
        self.assertEqual([e["row"] for e in events], [0])

    def test_validation_canonicalizes_and_rejects_bad_specs(self):
        got = validate_monitor_spec({"steps": [{"layer": 1, "n": 2, "sign": "-", "threshold": -3}]}, 3, 4)
        self.assertEqual(got["steps"][0]["threshold"], 3.0)
        for spec, message in [
            ({"steps": []}, "non-empty"),
            ({"steps": [{"layer": 3, "n": 0, "sign": "+", "threshold": 1}]}, "layer"),
            ({"steps": [{"layer": 0, "n": 4, "sign": "+", "threshold": 1}]}, "n is outside"),
            ({"steps": [{"layer": 0, "n": 0, "sign": "x", "threshold": 1}]}, "sign"),
        ]:
            with self.subTest(spec=spec), self.assertRaisesRegex(ValueError, message):
                validate_monitor_spec(spec, 3, 4)


if __name__ == "__main__":
    unittest.main()
