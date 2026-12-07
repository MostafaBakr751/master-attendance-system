
import os
from pathlib import Path

# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = ROOT_DIR / "dataset"
MODELS_DIR = ROOT_DIR / "models"
DATABASE_DIR = ROOT_DIR / "database"
REPORTS_DIR = ROOT_DIR / "reports"
ASSETS_DIR = ROOT_DIR / "assets"
CACHE_DIR = ROOT_DIR / ".cache"

# Model cache
os.environ["TORCH_HOME"] = str(CACHE_DIR / "torch")

# Application settings
APP_NAME = "MASTER"
APP_VERSION = "1.0.0"

# Camera settings
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Face model settings
FACE_IMAGE_SIZE = 160
EMBEDDING_SIZE = 512
FACE_MARGIN = 20
MIN_FACE_SIZE = 60
DETECTION_CONFIDENCE = 0.95
PRETRAINED_MODEL = "vggface2"

# Machine learning settings
RANDOM_STATE = 42

# Create required directories
for directory in [
    DATASET_DIR,
    MODELS_DIR,
    DATABASE_DIR,
    REPORTS_DIR,
    ASSETS_DIR,
    CACHE_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)
