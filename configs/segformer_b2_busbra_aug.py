from configs.segformer_b2_busbra import *

# Separate output directories: never overwrite baseline results.
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "augmented"
RESULTS_DIR = PROJECT_ROOT / "results" / "augmented"
VISUALIZATION_DIR = PROJECT_ROOT / "visualizations" / "augmented"
LOG_DIR = PROJECT_ROOT / "logs" / "augmented"

# Ensure directories exist.
for directory in [
    CHECKPOINT_DIR,
    RESULTS_DIR,
    VISUALIZATION_DIR,
    LOG_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)
