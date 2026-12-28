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

"""Driver-only, append-only packing progress, using committed shard receipts."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)


def _duration(seconds: float | None) -> str:
    if seconds is None:
        return "--:--:--"
    hours, remainder = divmod(max(0, int(seconds)), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class PackingProgress:
    """Report selected shards, including cached completions, without worker bars.

    Completed receipts are immutable and cached to avoid reading them repeatedly.
    ETA uses only shards completed during this invocation, excluding cached work.
    """

    def __init__(
        self,
        *,
        run_dir: str,
        shard_indices: dict[str, set[int]],
        interval: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.run_dir = run_dir.rstrip("/")
        self.shard_indices = shard_indices
        self.total = sum(len(indices) for indices in shard_indices.values())
        self.interval = max(1.0, interval)
        self._clock = clock
        self._started = clock()
        self._last_log: float | None = None
        self._baseline: int | None = None
        self._completed_paths: set[str] = set()
        self._completed: set[tuple[str, int]] = set()

    def update(self, fs: Any, *, force: bool = False, status: str = "packing") -> None:
        """Log a throttled snapshot; failed or incomplete receipts never advance it."""
        now = self._clock()
        if not force and self._last_log is not None and now - self._last_log < self.interval:
            return
        for dataset, indices in self.shard_indices.items():
            pattern = f"{self.run_dir}/datasets/{dataset}/*/receipts/shard_*.json"
            for path in fs.glob(pattern):
                if path in self._completed_paths:
                    continue
                try:
                    index = int(path.rsplit("/", 1)[-1].removeprefix("shard_").removesuffix(".json"))
                    if index not in indices:
                        continue
                    with fs.open(path, "r") as stream:
                        receipt = json.load(stream)
                    if receipt.get("status") == "completed":
                        self._completed_paths.add(path)
                        self._completed.add((dataset, index))
                except (OSError, ValueError):
                    # A worker may be replacing a started/failed receipt right now.
                    continue

        completed = len(self._completed)
        if self._baseline is None:
            self._baseline = completed
        elapsed = max(0.0, now - self._started)
        advanced = completed - self._baseline
        remaining = max(0, self.total - completed)
        eta = elapsed * remaining / advanced if advanced else (0.0 if not remaining else None)
        fraction = completed / self.total if self.total else 1.0
        filled = int(24 * fraction)
        bar = "━" * filled + "─" * (24 - filled)
        logger.info(
            "PACK [%s] %s/%s shards %5.1f%% | elapsed %s | ETA %s | %s",
            bar,
            f"{completed:,}",
            f"{self.total:,}",
            100 * fraction,
            _duration(elapsed),
            _duration(eta),
            status,
        )
        self._last_log = now
