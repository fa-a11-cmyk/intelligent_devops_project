
from pathlib import Path

BASE_DIR = Path(__file__).parent.resolve()

CONFIG = {
    "paths": {
        "log_path": str(BASE_DIR / "data"),
        "model_path": str(BASE_DIR / "models"),
        "output_path": str(BASE_DIR / "output"),
        "xes_file": str(BASE_DIR / "output/devops_event_log.xes"),
        "training_parquet": str(BASE_DIR / "output/training_events.parquet"),
    },
    "mining": {
        "variant": "inductive"   # "alpha", "heuristic", "inductive"
    },
    "ai": {
        "test_size": 0.2,
        "random_state": 42
    }
}
