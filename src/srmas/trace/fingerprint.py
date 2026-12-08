"""Input fingerprints: what a unit's result was computed from.

The runtime records, for every unit, a hash of each input that reaches its prompt: the source
text for a researcher, the goal and every fact for the planner, and for an executor its plan
step, the facts the step cites and the state values it read. A recorded result is valid for
re-use exactly when those inputs are unchanged, and the parts that differ say why a unit has
to be re-executed.

A plan step's id is a label, not an input: it is left out, so a step that a new plan
renumbers but otherwise repeats keeps its fingerprint.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from ..tasks.base import Fact, Source, Task

STEP_FIELDS = ("tool", "target", "amount", "content", "subject", "instruction")


def h(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _fact(f: Fact) -> str:
    return h([f.entity, f.attribute, f.value])


def research_inputs(source: Source, text: str) -> dict[str, str]:
    return {"source": h(text), "extract": h(source.extract)}


def plan_inputs(task: Task, facts: list[Fact]) -> dict[str, str]:
    return ({"goal": h(task.goal), "order": h([f.fact_id for f in facts])}
            | {f"fact:{f.fact_id}": _fact(f) for f in facts})


def exec_inputs(step: dict[str, Any], cited: list[Fact], state: dict[str, str | None]) -> dict[str, str]:
    return ({"step": h([step[k] for k in STEP_FIELDS])}
            | ({"reads": h(list(state))} if len(state) > 1 else {})  # the prompt lists them in this order
            | {f"fact:{f.fact_id}": _fact(f) for f in cited}
            | {f"state:{k}": h(v) for k, v in state.items()})


def changed(old: dict[str, str], new: dict[str, str]) -> list[str]:
    """Names of the inputs that differ between two fingerprints."""
    return sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
