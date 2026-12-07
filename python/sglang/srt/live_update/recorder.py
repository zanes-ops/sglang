# SPDX-License-Identifier: Apache-2.0
"""Per-process startup and serving stage recorder (#55337 1.3).

Keep this module stdlib-only: ``sglang/__init__.py`` arms the recorder before
``_redirect_third_party_caches()`` runs, so importing torch or FlashInfer here
would claim cache directories prematurely. ``StageMarkerSpec`` uses NamedTuple
for this exact stdlib-only bootstrap constraint.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Dict, Iterator, NamedTuple, Optional, Set, Tuple


class StageMarkerSpec(NamedTuple):
    """Declares an existing concrete SGLang function whose dynamic extent defines a stage."""

    stage: str
    rel_path: str
    qualname: str
    nested: bool = False


# Concrete startup and serving stage entry points on sglang.srt. Checked in CI
# by ``table_check.verify_stage_markers()``. Weight loading marks the concrete
# entry points that invoke ``loader.load_model(...)`` rather than the abstract
# ``BaseModelLoader.load_model`` stub.
STAGE_MARKERS: Tuple[StageMarkerSpec, ...] = (
    StageMarkerSpec(
        stage="load_other",
        rel_path="managers/scheduler.py",
        qualname="Scheduler.init_tp_model_worker",
    ),
    StageMarkerSpec(
        stage="weights",
        rel_path="model_executor/model_runner_components/load_model_utils.py",
        qualname="load_model_with_memory_saver",
        nested=True,
    ),
    StageMarkerSpec(
        stage="weights",
        rel_path="model_loader/__init__.py",
        qualname="get_model",
        nested=True,
    ),
    StageMarkerSpec(
        stage="weights",
        rel_path="weight_cache/daemon.py",
        qualname="WeightCacheDaemon.load",
        nested=True,
    ),
    StageMarkerSpec(
        stage="construct",
        rel_path="model_loader/loader.py",
        qualname="_initialize_model",
        nested=True,
    ),
    StageMarkerSpec(
        stage="pools",
        rel_path="managers/scheduler.py",
        qualname="Scheduler.init_memory_pools",
    ),
    StageMarkerSpec(
        stage="backends",
        rel_path="managers/scheduler.py",
        qualname="Scheduler.init_all_attention_backends",
    ),
    StageMarkerSpec(
        stage="graphs",
        rel_path="managers/scheduler.py",
        qualname="Scheduler.init_all_cuda_graphs",
    ),
    StageMarkerSpec(
        stage="serve",
        rel_path="managers/scheduler.py",
        qualname="Scheduler.run_event_loop",
    ),
    StageMarkerSpec(
        stage="forward",
        rel_path="model_executor/model_runner.py",
        qualname="ModelRunner.forward",
        nested=True,
    ),
)

_ACTIVE_STAGE_STACK: ContextVar[Tuple[str, ...]] = ContextVar(
    "sglang_live_update_stage_stack", default=("boot",)
)


class StageRecorder:
    """Associates executed Python code objects with active stage scopes."""

    def __init__(self) -> None:
        self._armed: bool = False
        self._pid: int = os.getpid()
        self._observation_epoch: int = 0
        self._function_stages: Dict[str, Set[str]] = {}
        self._first_callers: Dict[str, Tuple[str, ...]] = {}
        self._uncovered_boot_files: Set[str] = set()

    def is_armed(self) -> bool:
        return self._armed and os.getpid() == self._pid

    @property
    def observation_epoch(self) -> int:
        return self._observation_epoch

    def current_stage(self) -> str:
        stack = _ACTIVE_STAGE_STACK.get()
        return stack[-1] if stack else "boot"

    @contextmanager
    def stage(self, stage_name: str) -> Iterator[None]:
        """Push ``stage_name`` onto the context-local stage stack and restore on unwind."""
        prev = _ACTIVE_STAGE_STACK.get()
        token = _ACTIVE_STAGE_STACK.set((*prev, stage_name))
        try:
            yield
        finally:
            _ACTIVE_STAGE_STACK.reset(token)

    def record_hit(
        self,
        qual_key: str,
        *,
        stage_name: Optional[str] = None,
        caller_chain: Tuple[str, ...] = (),
    ) -> None:
        active = stage_name if stage_name is not None else self.current_stage()
        stages = self._function_stages.setdefault(qual_key, set())
        if active not in stages:
            stages.add(active)
            self._observation_epoch += 1
        caller_key = f"{qual_key}@{active}"
        if caller_chain and caller_key not in self._first_callers:
            self._first_callers[caller_key] = caller_chain

    def snapshot_raw(
        self,
    ) -> tuple[
        int,
        Dict[str, Tuple[str, ...]],
        Dict[str, Tuple[str, ...]],
        Tuple[str, ...],
    ]:
        stages_out = {
            k: tuple(sorted(v)) for k, v in sorted(self._function_stages.items())
        }
        return (
            self._observation_epoch,
            stages_out,
            dict(self._first_callers),
            tuple(sorted(self._uncovered_boot_files)),
        )

    def start(self) -> None:
        """Arm sys.monitoring hooks across startup and serving stages."""
        raise NotImplementedError(
            "sys.monitoring stage recorder lands with sgl-project/sglang#55337 1.3"
        )


_PROCESS_RECORDER = StageRecorder()


def get_process_recorder() -> StageRecorder:
    return _PROCESS_RECORDER
