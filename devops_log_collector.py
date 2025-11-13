
"""
DevOps Event Log Collector
- Ingests raw DevOps signals (or a prepared CSV/Excel) and produces an XES event log for PM4Py.
- Creates a compact training dataframe for AI models.
"""
from __future__ import annotations
import os, json, datetime as dt
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Iterable, Optional

import pandas as pd
from pm4py.objects.conversion.log import converter as log_converter
from pm4py.objects.log.exporter.xes import exporter as xes_exporter

from config import CONFIG

@dataclass
class DevOpsEvent:
    case_id: str
    activity: str
    timestamp: pd.Timestamp
    resource: str = "system"
    status: str = "COMPLETED"
    project: Optional[str] = None
    phase: Optional[str] = None

class DevOpsEventCollector:
    def __init__(self):
        self.events: List[DevOpsEvent] = []

    # --- Example stub connectors (replace with real APIs for Jenkins/GitLab/K8s/Jira) ---
    def from_dataframe(self, df: pd.DataFrame,
                       case_col="Project",
                       activity_col="Task Name",
                       ts_col="Timestamp",
                       resource_col="Assigned To",
                       phase_col="Faces",
                       status_col="Status") -> "DevOpsEventCollector":
        """Load events from a normalized dataframe (e.g., your Excel)."""
        if ts_col not in df.columns:
            raise ValueError(f"Timestamp column '{ts_col}' not found in dataframe.")
        for _, row in df.iterrows():
            ts = pd.to_datetime(row[ts_col], errors="coerce")
            if pd.isna(ts):
                # skip rows without timestamps
                continue
            ev = DevOpsEvent(
                case_id=str(row.get(case_col, "CASE-UNKNOWN")),
                activity=str(row.get(activity_col, "Activity")),
                timestamp=ts,
                resource=str(row.get(resource_col, "system")),
                status=str(row.get(status_col, "COMPLETED")),
                project=str(row.get(case_col, None)),
                phase=str(row.get(phase_col, None))
            )
            self.events.append(ev)
        return self

    # --- Build PM4Py XES from events ---
    def to_event_dataframe(self) -> pd.DataFrame:
        if not self.events:
            return pd.DataFrame(columns=["case:concept:name","concept:name","time:timestamp","org:resource","status","project","phase"])
        data = [{
            "case:concept:name": e.case_id,
            "concept:name": e.activity,
            "time:timestamp": pd.to_datetime(e.timestamp),
            "org:resource": e.resource,
            "status": e.status,
            "project": e.project,
            "phase": e.phase
        } for e in self.events]
        return pd.DataFrame(data).sort_values("time:timestamp")

    def export_xes(self, df_events: pd.DataFrame, path: str) -> str:
        log = log_converter.apply(df_events, variant=log_converter.Variants.TO_EVENT_LOG)
        xes_exporter.apply(log, path)
        return path

    def generate_stats(self, df_events: pd.DataFrame) -> Dict[str, Any]:
        stats = {
            "events": int(len(df_events)),
            "cases": int(df_events["case:concept:name"].nunique() if len(df_events) else 0),
            "activities": int(df_events["concept:name"].nunique() if len(df_events) else 0),
            "start": str(df_events["time:timestamp"].min()) if len(df_events) else None,
            "end": str(df_events["time:timestamp"].max()) if len(df_events) else None
        }
        return stats

def main():
    paths = CONFIG["paths"]
    output_xes = paths["xes_file"]
    output_dir = paths["output_path"]
    os.makedirs(output_dir, exist_ok=True)

    # Example ingestion path: Excel produced earlier
    # The Excel should include: Project, Task Name, Faces, Assigned To, Timestamp, Status
    excel_candidates = [p for p in os.listdir(paths["log_path"]) if p.lower().endswith((".xlsx",".xls",".csv"))]
    if not excel_candidates:
        print("No Excel/CSV found in data/. Place your enriched tasks file there.")
        return

    src = os.path.join(paths["log_path"], excel_candidates[0])
    if src.lower().endswith(".csv"):
        df = pd.read_csv(src)
    else:
        df = pd.read_excel(src)

    collector = DevOpsEventCollector().from_dataframe(df)
    df_events = collector.to_event_dataframe()
    xes_path = collector.export_xes(df_events, output_xes)

    # Save a compact parquet for AI training
    train_df = (df_events
                .rename(columns={
                    "case:concept:name":"case_id",
                    "concept:name":"activity",
                    "time:timestamp":"timestamp",
                    "org:resource":"resource"
                }))
    train_df.to_parquet(paths["training_parquet"], index=False)

    stats = collector.generate_stats(df_events)
    with open(os.path.join(output_dir, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2, default=str)

    print("✅ Event log exported:", xes_path)
    print("📊 Stats:", json.dumps(stats, indent=2))

if __name__ == "__main__":
    main()
