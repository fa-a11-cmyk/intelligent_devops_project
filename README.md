
# Intelligent DevOps (Prototype)

## How to run (local)

1) Put your enriched Excel/CSV into `data/` with columns at least:
   - Project, Task Name, Faces, Assigned To, Timestamp, Status

2) Generate the XES event log + training parquet
```
python devops_log_collector.py
```

3) Run process discovery
```
python devops_process_discovery.py
```

4) Train AI models
```
python ai_decision_engine.py
```

5) Run the orchestrator demo
```
python intelligent_orchestrator.py
```

Outputs will be in `output/` and models in `models/`.
