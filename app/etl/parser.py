from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber

from app.config import (
    CHUNK_SIZE, CHUNK_OVERLAP,
    CORK_DEDICATED, CORK_TOTAL, NAT_DEDICATED, NAT_TOTAL,
    BASELINE_EMP, TARGET_EMP, PROJ_YEARS, BASELINE_YEAR, TARGET_YEAR,
    TABLE_32_PAGE, TABLE_71_PAGE,
    TOTAL_JOBS_VERBATIM,
)

_APPROX_MARKERS = {"foreword", "executive summary", "key findings", "recommendations"}

_SECTIONS = {
    "4.3 estimated cyber security employment": ("employment", "exact"),
    "estimated cyber security employment":     ("employment", "exact"),
    "4.2 estimated cyber security revenue":    ("revenue",    "exact"),
    "3.4 location":                            ("location",   "exact"),
    "location of cyber":                       ("location",   "exact"),
    "7.2 growth potential":                    ("growth",     "exact"),
    "growth potential":                        ("growth",     "exact"),
    "economic contribution":                   ("economic",   "exact"),
    "labour market":                           ("labour",     "exact"),
    "benchmarking":                            ("benchmark",  "exact"),
    "methodology":                             ("appendix",   "exact"),
}


@dataclass
class Chunk:
    text:         str
    page:         int      # report-facing page number
    pdf_page:     int      # 0-based pymupdf page index
    section:      str
    precision:    str      # "exact" | "approximate"
    chunk_id:     str = ""

    @property
    def metadata(self) -> dict:
        return {
            "page":      self.page,
            "pdf_page":  self.pdf_page,
            "section":   self.section,
            "precision": self.precision,
        }


def _report_page(text: str, pdf_idx: int) -> int:
    """Parse the printed page number from header/footer text."""
    for pat in [
        r"^(\d{1,2})\s+CYBER IRELAND",
        r"STATE OF THE CYBER SECURITY SECTOR IN IRELAND\s+(\d{1,3})",
    ]:
        m = re.search(pat, text, re.MULTILINE | re.IGNORECASE)
        if m:
            try:
                return int(m.group(1))
            except ValueError:
                pass
    return max(1, pdf_idx * 2 - 1)


def _classify(text: str, current: str) -> tuple[str, str]:
    """Return (section, precision)."""
    tl = text.lower()
    for marker in _APPROX_MARKERS:
        if marker in tl[:600]:
            return "summary", "approximate"
    for keyword, (sec, prec) in _SECTIONS.items():
        if keyword in tl:
            return sec, prec
    return current, "exact"