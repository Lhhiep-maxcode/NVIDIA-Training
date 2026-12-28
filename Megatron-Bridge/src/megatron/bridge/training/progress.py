# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Append-only training progress: safe for torchrun, tee, and ordinary log files."""

import math
import time
from collections.abc import Callable, Mapping
from typing import Any


def _duration(seconds: float | None) -> str:
    if seconds is None:
        return "--:--:--"
    hours, remainder = divmod(max(0, int(seconds)), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class TrainingProgress:
    """Render snapshots without threads, terminal rewrites, or distributed operations.

    Counters and elapsed time cover this invocation, including when resuming a
    checkpoint. Iteration progress includes rejected updates, matching train_iters.
    """

    def __init__(self, *, total: int, start: int, interval: int, clock: Callable[[], float] = time.monotonic) -> None:
        self.total = total
        self.start = start
        self.interval = max(1, interval)
        self.skipped = 0
        self.nonfinite = 0
        self._clock = clock
        self._started = clock()

    def update(
        self,
        *,
        step: int,
        skipped: bool,
        nonfinite: bool,
        learning_rate: float | None,
        losses: Mapping[str, Any],
        grad_norm: float | None,
    ) -> str | None:
        """Count every attempted update, rendering at the configured log interval."""
        self.skipped += int(skipped)
        self.nonfinite += int(skipped and nonfinite)
        if step % self.interval and step != self.start + 1 and step < self.total:
            return None

        elapsed = max(0.0, self._clock() - self._started)
        advanced = step - self.start
        eta = elapsed * max(0, self.total - step) / advanced if advanced > 0 else None
        fraction = min(1.0, max(0.0, step / self.total)) if self.total else 1.0
        filled = int(24 * fraction)
        bar = "━" * filled + "─" * (24 - filled)
        loss = losses.get("lm loss")
        if loss is not None and hasattr(loss, "item"):
            loss = loss.item()
        loss_text = f"{float(loss):.5f}" if loss is not None else "--"
        lr_text = f"{learning_rate:.3e}" if learning_rate is not None else "--"
        grad_text = f"{grad_norm:.3f}" if grad_norm is not None and math.isfinite(grad_norm) else "--"
        return (
            f"TRAIN [{bar}] {step:,}/{self.total:,} {fraction:5.1%}"
            f" | elapsed {_duration(elapsed)} | ETA {_duration(eta)}"
            f" | loss {loss_text} | lr {lr_text} | grad {grad_text}"
            f" | skipped(run) {self.skipped:,} | NaN/Inf(run) {self.nonfinite:,}"
        )
