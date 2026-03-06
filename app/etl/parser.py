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


def _chunk_text(text: str, page: int, pdf_page: int,
                section: str, precision: str) -> list[Chunk]:
    words = text.split()
    if not words:
        return []
    chunks, start, idx = [], 0, 0
    while start < len(words):
        end = min(start + CHUNK_SIZE, len(words))
        body = " ".join(words[start:end])
        cid  = hashlib.md5(f"{pdf_page}_{idx}_{body[:60]}".encode()).hexdigest()[:14]
        chunks.append(Chunk(body, page, pdf_page, section, precision, cid))
        idx += 1
        if end == len(words):
            break
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


# Table processors 

def _table_chunk(text: str, page: int, section: str) -> Chunk:
    cid = hashlib.md5(f"table_{section}_{text[:60]}".encode()).hexdigest()[:14]
    return Chunk(text, page, 0, "table", "exact", cid)

def _process_table32(rows: list[list], page: int) -> dict:
    """Table 3.2 — regional offices. Enrich with computed concentration."""
    records = []
    cork = ireland = None
    for row in rows[1:]:
        if not any(c for c in row if c):
            continue
        vals = [str(v or "").strip() for v in row]
        region = vals[0] if vals else ""
        def _int(s: str) -> int:
            try: return int(re.sub(r"[^\d]", "", s))
            except: return 0
        total = _int(vals[1]) if len(vals) > 1 else 0
        ded   = _int(vals[2]) if len(vals) > 2 else 0
        div   = _int(vals[3]) if len(vals) > 3 else 0
        rec   = {"region": region, "total": total, "dedicated": ded, "diversified": div,
                 "pct": round(ded/total*100, 4) if total else 0}
        records.append(rec)
        if "cork" in region.lower():    cork    = rec
        if "ireland" in region.lower(): ireland = rec

    c = cork    or {"total": CORK_TOTAL,   "dedicated": CORK_DEDICATED}
    i = ireland or {"total": NAT_TOTAL,    "dedicated": NAT_DEDICATED}
    return {
        "table_id": "table_3_2", "page": page,
        "records": records,
        "computed": {
            "cork_total":    c["total"],    "cork_dedicated":    c["dedicated"],
            "cork_pct":      round(c["dedicated"] / c["total"] * 100, 4),
            "nat_total":     i["total"],    "nat_dedicated":     i["dedicated"],
            "nat_pct":       round(i["dedicated"] / i["total"] * 100, 4),
            "diff_pp":       round((c["dedicated"]/c["total"] - i["dedicated"]/i["total"]) * 100, 4),
        },
    }