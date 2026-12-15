"""Portable data paths for the R2 release; training does not download data."""
import os
from pathlib import Path
WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_ROOT = WORKSPACE_ROOT.parent

def data_root(value=None):
    configured = value if value is not None else os.environ.get("SSML_R2_DATA_ROOT")
    return Path(configured).expanduser().resolve() if configured else ORIGINAL_ROOT / "data"

def downloads_allowed(directory):
    return False

def require_local_download(directory, dataset):
    raise FileNotFoundError(f"{dataset} is missing under {directory}. Training treats data as read-only. "
                            "Prepare the dataset separately and set SSML_R2_DATA_ROOT.")
