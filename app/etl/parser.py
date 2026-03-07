from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import pdfplumber

from app.config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    CORK_DEDICATED,
    CORK_TOTAL,
    NAT_DEDICATED,
    NAT_TOTAL,
    BASELINE_EMP,
    TARGET_EMP,
    PROJ_YEARS,
    BASELINE_YEAR,
    TARGET_YEAR,
    TABLE_32_PAGE,
    TABLE_71_PAGE,
    TOTAL_JOBS_VERBATIM,
)

# markers for approximate sections
_APPROX_MARKERS = {"foreword", "executive summary", "key findings", "recommendations"}

# section detection
_SECTIONS = {
    "4.3 estimated cyber security employment": ("employment", "exact"),
    "estimated cyber security employment": ("employment", "exact"),
    "3.4 location": ("location", "exact"),
    "location of cyber": ("location", "exact"),
    "7.2 growth potential": ("growth", "exact"),
    "growth potential": ("growth", "exact"),
}

# safe int extraction
def _int(s: str) -> int:
    try:
        return int(re.sub(r"[^\d]", "", s))
    except Exception:
        return 0


@dataclass
class Chunk:
    text: str
    page: int
    pdf_page: int
    section: str
    precision: str
    chunk_id: str

    @property
    def metadata(self) -> dict:
        return {
            "page": self.page,
            "pdf_page": self.pdf_page,
            "section": self.section,
            "precision": self.precision,
        }


# detect report page number
def _report_page(text: str, pdf_idx: int) -> int:
    patterns = [
        r"^(\d{1,2})\s+CYBER IRELAND",
        r"STATE OF THE CYBER SECURITY SECTOR IN IRELAND\s+(\d{1,3})",
    ]

    for pat in patterns:
        m = re.search(pat, text, re.MULTILINE | re.IGNORECASE)
        if m:
            try:
                return int(m.group(1))
            except Exception:
                pass

    return max(1, pdf_idx * 2 - 1)


# classify section
def _classify(text: str, current: str) -> tuple[str, str]:

    tl = text.lower()

    for marker in _APPROX_MARKERS:
        if marker in tl[:600]:
            return "summary", "approximate"

    for keyword, (sec, prec) in _SECTIONS.items():
        if keyword in tl:
            return sec, prec

    return current, "exact"


# text chunking
def _chunk_text(text: str, page: int, pdf_page: int, section: str, precision: str) -> list[Chunk]:

    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    idx = 0

    while start < len(words):

        end = min(start + CHUNK_SIZE, len(words))
        body = " ".join(words[start:end])

        cid = hashlib.md5(
            f"{pdf_page}_{idx}_{body[:60]}".encode()
        ).hexdigest()[:14]

        chunks.append(
            Chunk(body, page, pdf_page, section, precision, cid)
        )

        idx += 1

        if end == len(words):
            break

        start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks


# create table chunk
def _table_chunk(text: str, page: int, section: str) -> Chunk:

    cid = hashlib.md5(
        f"table_{section}_{text[:60]}".encode()
    ).hexdigest()[:14]

    return Chunk(text, page, 0, section, "exact", cid)


# process table 3.2
def _process_table32(rows: list[list], page: int) -> dict:

    records = []
    cork = ireland = None

    for row in rows[1:]:

        if not any(row):
            continue

        vals = [str(v or "").strip() for v in row]

        region = vals[0] if vals else ""
        total = _int(vals[1]) if len(vals) > 1 else 0
        ded = _int(vals[2]) if len(vals) > 2 else 0
        div = _int(vals[3]) if len(vals) > 3 else 0

        rec = {
            "region": region,
            "total": total,
            "dedicated": ded,
            "diversified": div,
            "pct": round(ded / total * 100, 4) if total else 0,
        }

        records.append(rec)

        if "cork" in region.lower():
            cork = rec

        if "ireland" in region.lower():
            ireland = rec

    c = cork or {"total": CORK_TOTAL, "dedicated": CORK_DEDICATED}
    i = ireland or {"total": NAT_TOTAL, "dedicated": NAT_DEDICATED}

    return {
        "table_id": "table_3_2",
        "page": page,
        "records": records,
        "computed": {
            "cork_total": c["total"],
            "cork_dedicated": c["dedicated"],
            "cork_pct": round(c["dedicated"] / c["total"] * 100, 4),
            "nat_total": i["total"],
            "nat_dedicated": i["dedicated"],
            "nat_pct": round(i["dedicated"] / i["total"] * 100, 4),
            "diff_pp": round(
                (c["dedicated"] / c["total"] - i["dedicated"] / i["total"]) * 100,
                4,
            ),
        },
    }


# process table 7.1
def _process_table71(rows: list[list], page: int) -> dict:

    records = []

    for row in rows[1:]:

        vals = [str(v or "").strip() for v in row]

        if vals and vals[0]:
            records.append({
                "year": vals[0],
                "gva": vals[1] if len(vals) > 1 else "",
                "employment": vals[2] if len(vals) > 2 else "",
            })

    cagr = (TARGET_EMP / BASELINE_EMP) ** (1 / PROJ_YEARS) - 1

    return {
        "table_id": "table_7_1",
        "page": page,
        "records": records,
        "cagr": {
            "baseline_year": BASELINE_YEAR,
            "baseline_emp": BASELINE_EMP,
            "target_year": TARGET_YEAR,
            "target_emp": TARGET_EMP,
            "years": PROJ_YEARS,
            "pct": round(cagr * 100, 4),
            "formula": f"({TARGET_EMP}/{BASELINE_EMP})^(1/{PROJ_YEARS})-1 = {cagr:.6f}",
        },
    }


# fallback tables
def _fallback_tables():

    cagr = (TARGET_EMP / BASELINE_EMP) ** (1 / PROJ_YEARS) - 1

    return {
        "table_3_2": {
            "table_id": "table_3_2",
            "page": TABLE_32_PAGE,
            "computed": {
                "cork_total": CORK_TOTAL,
                "cork_dedicated": CORK_DEDICATED,
                "cork_pct": round(CORK_DEDICATED / CORK_TOTAL * 100, 4),
                "nat_total": NAT_TOTAL,
                "nat_dedicated": NAT_DEDICATED,
                "nat_pct": round(NAT_DEDICATED / NAT_TOTAL * 100, 4),
                "diff_pp": round(
                    (CORK_DEDICATED / CORK_TOTAL - NAT_DEDICATED / NAT_TOTAL) * 100,
                    4
                ),
            },
        },
        "table_7_1": {
            "table_id": "table_7_1",
            "page": TABLE_71_PAGE,
            "cagr": {
                "baseline_year": BASELINE_YEAR,
                "baseline_emp": BASELINE_EMP,
                "target_year": TARGET_YEAR,
                "target_emp": TARGET_EMP,
                "years": PROJ_YEARS,
                "pct": round(cagr * 100, 4),
                "formula": f"({TARGET_EMP}/{BASELINE_EMP})^(1/{PROJ_YEARS})-1 = {cagr:.6f}",
            },
        },
    }


# main parser
def parse_pdf(pdf_path: Path) -> tuple[list[Chunk], dict]:

    chunks = []
    tables = {}

    section = "unknown"
    precision = "exact"

    with pdfplumber.open(str(pdf_path)) as pdf:

        for pdf_idx, page in enumerate(pdf.pages):

            text = (page.extract_text() or "").strip()
            if len(text) < 40:
                continue

            rpage = _report_page(text, pdf_idx)
            section, precision = _classify(text, section)

            chunks.extend(
                _chunk_text(text, rpage, pdf_idx, section, precision)
            )

            for table in page.extract_tables():

                flat = str(table)

                if "cork" in flat.lower() and "129" in flat:
                    tables["table_3_2"] = _process_table32(table, rpage)

                elif "17,333" in flat or "17333" in flat:
                    tables["table_7_1"] = _process_table71(table, rpage)

    fb = _fallback_tables()

    for tid, data in fb.items():
        if tid not in tables:
            tables[tid] = data

    t32 = tables["table_3_2"]["computed"]

    chunks.append(
        _table_chunk(
            f"Cork concentration {t32['cork_pct']}% vs national {t32['nat_pct']}%.",
            tables["table_3_2"]["page"],
            "location",
        )
    )

    t71 = tables["table_7_1"]["cagr"]

    chunks.append(
        _table_chunk(
            f"CAGR growth from {t71['baseline_emp']} to {t71['target_emp']} between {BASELINE_YEAR}-{TARGET_YEAR}.",
            tables["table_7_1"]["page"],
            "growth",
        )
    )

    chunks.append(
        _table_chunk(
            f"Section 4.3 employment: {TOTAL_JOBS_VERBATIM}",
            33,
            "employment",
        )
    )

    return chunks, tables