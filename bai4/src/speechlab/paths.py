"""Project-relative locations shared by CLI and Streamlit."""
from pathlib import Path

ARTIFACTS = Path("artifacts")
MODEL_DIR = ARTIFACTS / "models"
FEATURE_CACHE_DIR = ARTIFACTS / "cache"
