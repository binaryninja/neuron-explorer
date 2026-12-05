"""Low-overhead temporal matching over selected MLP-neuron activations.

The model already materializes ``silu(gate) * up`` as the input to each
``down_proj``. ``ActivationSequenceMonitor`` retains a scalar tensor view for
only the currently expected sequence step (and the first step when needed for
overlap). Nothing in a model hook is copied or synchronized. After the normal
decode sampling synchronization, those few scalars move to the CPU and a tiny
automaton advances there. This eager-HF design avoids launching threshold and
state-management kernels and makes steady-state work independent of sequence
length.

A sequence step has the form::

    {"layer": 22, "n": 2742, "sign": "+", "threshold": 10.0}

``sign='+'`` means activation >= ``abs(threshold)`` and ``sign='-'`` means
activation <= ``-abs(threshold)``.  Steps advance at most once per processed
token.  ``max_gap`` is the number of non-matching tokens allowed between
successive steps (zero means contiguous tokens).
"""
from __future__ import annotations

import math

import torch


MAX_MONITOR_STEPS = 64
MAX_MONITOR_GAP = 4096


def validate_monitor_spec(spec, n_layers: int, n_neurons: int):
    """Return a small canonical, JSON-serializable monitor specification."""
    if not isinstance(spec, dict):
        raise ValueError("monitor must be an object")
    raw = spec.get("steps")
    if not isinstance(raw, list) or not raw:
        raise ValueError("monitor.steps must be a non-empty array")
    if len(raw) > MAX_MONITOR_STEPS:
        raise ValueError(f"monitor supports at most {MAX_MONITOR_STEPS} steps")
    gap = int(spec.get("max_gap", 0))
    if not 0 <= gap <= MAX_MONITOR_GAP:
        raise ValueError(f"monitor.max_gap must be between 0 and {MAX_MONITOR_GAP}")

    steps = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"monitor.steps[{i}] must be an object")
        try:
            layer, neuron = int(item["layer"]), int(item["n"])
            threshold = float(item["threshold"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"monitor.steps[{i}] needs integer layer/n and numeric threshold") from exc
        sign = item.get("sign")
        if sign not in ("+", "-"):
            raise ValueError(f"monitor.steps[{i}].sign must be '+' or '-'")
        if not 0 <= layer < n_layers:
            raise ValueError(f"monitor.steps[{i}].layer is outside 0..{n_layers - 1}")
        if not 0 <= neuron < n_neurons:
            raise ValueError(f"monitor.steps[{i}].n is outside 0..{n_neurons - 1}")
        if not math.isfinite(threshold):
            raise ValueError(f"monitor.steps[{i}].threshold must be finite")
        steps.append({"layer": layer, "n": neuron, "sign": sign, "threshold": abs(threshold)})
    return {"steps": steps, "max_gap": gap}


class ActivationSequenceMonitor:
    """Zero-copy-in-hook matcher for one sequence across decode tokens."""

    def __init__(self, spec, batch_size: int, device, n_layers: int, n_neurons: int):
        if batch_size < 1:
            raise ValueError("monitor batch size must be positive")
        self.spec = validate_monitor_spec(spec, n_layers, n_neurons)
        self.steps = self.spec["steps"]
        self.batch_size = int(batch_size)
        self.device = torch.device(device)
        self.width = len(self.steps)
        self.max_gap = self.spec["max_gap"]

        self.state = torch.zeros(self.batch_size, dtype=torch.long)
        self.gap = torch.zeros(self.batch_size, dtype=torch.long)
        self.history = torch.zeros(self.batch_size, self.width, dtype=torch.float32)
        self._active_cpu = [True] * self.batch_size
        self.by_layer = {}
        self._needed = set()
        self._captured = {}
        self.pending = None
        self._rebuild_routes()

    def _rebuild_routes(self):
        # Each row needs its expected step. Step zero is also retained when a
        # partial match may fail and immediately restart on the same token.
        self._needed = {int(self.state[r]) for r in range(self.batch_size) if self._active_cpu[r]}
        if any(self._active_cpu[r] and self.state[r] > 0 for r in range(self.batch_size)):
            self._needed.add(0)
        routes = {}
        for col in sorted(self._needed):
            step = self.steps[col]
            routes.setdefault(step["layer"], []).append((col, step["n"]))
        self.by_layer = routes

    def observe(self, layer: int, activations: torch.Tensor):
        """Called inside ``down_proj``'s pre-hook; performs no device-to-host work."""
        route = self.by_layer.get(layer)
        if not route:
            return
        x = activations[:, -1, :] if activations.dim() == 3 else activations
        # Basic indexing returns a view. Keep the producer tensor alive until
        # flush(), after the next sampled-token read has synchronized the
        # stream; do not launch a gather/cast/copy kernel here.
        for column, neuron in route:
            self._captured[column] = x[:, neuron]

    def set_active(self, active):
        """Stop advancing rows that have emitted EOS."""
        active = [bool(x) for x in active]
        if active != self._active_cpu:
            self._active_cpu = active
            self._rebuild_routes()

    def _matches(self, column: int, value: float):
        step = self.steps[column]
        return value >= step["threshold"] if step["sign"] == "+" else value <= -step["threshold"]

    def advance(self, token_ids, positions, token_texts=None):
        """Advance once for the just-processed token and retain a tiny pending result.

        ``flush`` should normally be called after the next sampling operation,
        whose token read already synchronizes the CUDA stream.  This avoids an
        additional per-token synchronization for monitoring.
        """
        if self.pending is not None:
            raise RuntimeError("monitor.advance called before the previous token was flushed")
        self.pending = {
            "token_ids": list(token_ids),
            "positions": list(positions),
            "token_texts": list(token_texts or [None] * self.batch_size),
        }

    def flush(self):
        """Advance after decode synchronization and return completed-match events."""
        if self.pending is None:
            return []
        pending, self.pending = self.pending, None
        missing = self._needed - self._captured.keys()
        if missing:
            raise RuntimeError(f"monitor did not observe sequence steps {sorted(missing)}")
        # Sampling has already synchronized the model stream in the normal
        # decode path. These are one-to-few-element transfers and never include
        # an activation vector.
        scores = {col: tensor.detach().cpu().float().tolist() for col, tensor in self._captured.items()}
        self._captured = {}
        events = []
        for row in range(self.batch_size):
            if not self._active_cpu[row]:
                continue
            current = int(self.state[row])
            expected = scores[current][row]
            if self._matches(current, expected):
                self.history[row, current] = expected
                self.gap[row] = 0
                if current == self.width - 1:
                    events.append({
                        "row": row,
                        "position": pending["positions"][row],
                        "token_id": pending["token_ids"][row],
                        "token": pending["token_texts"][row],
                        "values": [round(float(x), 5) for x in self.history[row]],
                    })
                    self.state[row] = 0
                    self.history[row].zero_()
                else:
                    self.state[row] = current + 1
                continue
            if current > 0 and self.gap[row] < self.max_gap:
                self.gap[row] += 1
                continue
            self.state[row] = 0
            self.gap[row] = 0
            self.history[row].zero_()
            first = scores[0][row]
            if self._matches(0, first):
                self.history[row, 0] = first
                if self.width == 1:
                    events.append({
                        "row": row, "position": pending["positions"][row],
                        "token_id": pending["token_ids"][row], "token": pending["token_texts"][row],
                        "values": [round(float(first), 5)],
                    })
                    self.history[row].zero_()
                else:
                    self.state[row] = 1
        self._rebuild_routes()
        return events
