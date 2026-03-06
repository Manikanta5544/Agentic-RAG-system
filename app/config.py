import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Paths
ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "data"
LOGS_DIR = ROOT / "logs"
CHROMA_DIR = ROOT / "chroma_db"
PDF_PATH = DATA_DIR / "report.pdf"

LOGS_DIR.mkdir(exist_ok=True)
CHROMA_DIR.mkdir(exist_ok=True)