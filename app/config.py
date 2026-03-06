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

# LLM
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = "llama-3.3-70b-versatile"

# Embeddings
EMBED_MODEL = "all-MiniLM-L6-v2"
COLLECTION = "cyber_ireland_2022"

# Chunking
CHUNK_SIZE = 700   
CHUNK_OVERLAP = 100  

# Retrieval
TOP_K = 6
RRF_K = 60    # Reciprocal Rank Fusion constant

# Agent
MAX_RETRIES = 2
MIN_CONFIDENCE = 0.70


# Region aliases
# "South-West" never appears in the PDF. The document uses county names.
REGION_ALIASES: dict[str, str] = {
    "south-west": "cork",
    "south west": "cork",
    "southwest":  "cork",
    "munster":    "cork",
    "west":       "galway",
    "mid-west":   "limerick",
    "mid west":   "limerick",
    "capital":    "dublin",
}

# Test 1: PDF page 16 (report page 33), Section 4.3
TOTAL_JOBS          = 7351
TOTAL_JOBS_PAGE     = 33
TOTAL_JOBS_SECTION  = "4.3"
TOTAL_JOBS_VERBATIM = (
    "We estimate that there are 7,351 cyber security professionals "
    "(full-time equivalents) working across Ireland's cyber security sector."
)

# Test 2: PDF page 14 (report page 29), Table 3.2
CORK_DEDICATED      = 37
CORK_TOTAL          = 129
NAT_DEDICATED       = 191
NAT_TOTAL           = 734
TABLE_32_PAGE       = 29

# Test 3: PDF page 26 (report page 53), Table 7.1
BASELINE_YEAR       = 2021
BASELINE_EMP        = 7_351
TARGET_YEAR         = 2030
TARGET_EMP          = 17_333
PROJ_YEARS          = TARGET_YEAR - BASELINE_YEAR   # 9
TABLE_71_PAGE       = 53