
"""
Intelligent DevOps Orchestrator
- Loads the trained models and event logs
- For each incoming pipeline, computes features and makes a decision
"""
import asyncio, os, pandas as pd, numpy as np
from config import CONFIG
from ai_decision_engine import generate_intelligent_decision

class IntelligentDevOpsOrchestrator:
    def __init__(self):
        paths = CONFIG["paths"]
        self.training_df = pd.read_parquet(paths["training_parquet"])

    def _baseline_case_features(self) -> dict:
        # simple heuristic baseline from historical mean
        g = self.training_df.groupby("case_id")
        feats = pd.DataFrame({
            "case_id": g.size().index,
            "activity_count": g["activity"].count().values,
            "resource_count": g["resource"].nunique().values,
            "avg_hour": g["timestamp"].dt.hour.mean().values
        })
        return feats[["activity_count","resource_count","avg_hour"]].mean().to_dict()

    async def process_new_pipeline(self, pipeline_meta: dict) -> dict:
        # Merge pipeline hints with historical baseline
        base = self._baseline_case_features()
        base.update({
            "activity_count": pipeline_meta.get("activity_count", base["activity_count"]),
            "resource_count": pipeline_meta.get("resource_count", base["resource_count"]),
            "avg_hour": pipeline_meta.get("avg_hour", base["avg_hour"])
        })
        decision = generate_intelligent_decision(base)
        decision["pipeline"] = pipeline_meta
        return decision

async def demo():
    orch = IntelligentDevOpsOrchestrator()
    decision = await orch.process_new_pipeline({
        "pipeline_id": "BUILD-2025-001",
        "branch": "feature/intelligent-devops",
        "activity_count": 12,
        "resource_count": 5,
        "avg_hour": 14
    })
    print("🧠 Decision:", decision)

if __name__ == "__main__":
    asyncio.run(demo())
