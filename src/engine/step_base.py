
# src/engine/step_base.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, Optional, List
import pandas as pd


@dataclass
class StepContext:
    rng: Any
    models: Dict[str, Dict[str, Any]]
    config: Dict[str, Any]
    step: int
    trace_rows: Optional[List[dict]] = None
    mc_id: Optional[int] = None
    record_trace: bool = True


class Step:
    name: str = "base"

    def mask(self, state: pd.DataFrame, ctx: StepContext) -> pd.Series:
        return pd.Series(True, index=state.index)

    def run(self, state: pd.DataFrame, ctx: StepContext) -> None:
        raise NotImplementedError
