
# src/engine/executor.py
from __future__ import annotations
import pandas as pd
from typing import List
from src.engine.step_base import Step, StepContext

class PipelineExecutor:
    def __init__(self, steps: List[Step]):
        self.steps = steps

    def run_one_time_step(self, state: pd.DataFrame, ctx: StepContext):
        for s in self.steps:
            m = s.mask(state, ctx)
            if m.any():
                s.run(state, ctx)
