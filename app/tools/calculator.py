from __future__ import annotations
from typing import Any


def cagr(initial: float, final: float, years: int) -> dict[str, Any]:
    """CAGR = (final/initial)^(1/years) - 1"""
    if initial <= 0 or final <= 0 or years <= 0:
        raise ValueError(f"Invalid inputs: initial={initial}, final={final}, years={years}")
    rate = (final / initial) ** (1.0 / years) - 1.0
    pct  = rate * 100.0
    # Self-verify
    reconstructed = initial * (1 + rate) ** years
    err = abs(reconstructed - final) / final * 100
    return {
        "operation":        "cagr",
        "inputs":           {"initial": initial, "final": final, "years": years},
        "result":           round(rate, 8),
        "pct":              round(pct, 4),
        "result_formatted": f"{pct:.2f}%",
        "formula":          f"({int(final):,}/{int(initial):,})^(1/{years})-1 = {rate:.6f} = {pct:.4f}%",
        "verified":         err < 0.01,
        "human": (
            f"To grow from {int(initial):,} to {int(final):,} jobs over {years} years "
            f"requires a CAGR of {pct:.2f}% per annum."
        ),
    }


def regional_concentration(
    region: str,
    region_ded: int, region_total: int,
    nat_ded: int,    nat_total: int,
) -> dict[str, Any]:
    """Pure-play concentration comparison for Table 3.2."""
    r_pct = region_ded / region_total * 100
    n_pct = nat_ded    / nat_total    * 100
    diff  = r_pct - n_pct
    direction = "above" if diff >= 0 else "below"
    return {
        "operation": "regional_concentration",
        "region":  {"name": region, "dedicated": region_ded,
                    "total": region_total, "pct": round(r_pct, 4)},
        "national":{"name": "Ireland", "dedicated": nat_ded,
                    "total": nat_total,  "pct": round(n_pct, 4)},
        "diff_pp":        round(abs(diff), 4),
        "direction":      direction,
        "result_formatted": (
            f"{region} ({r_pct:.2f}%) is {abs(diff):.2f} pp {direction} "
            f"the national average ({n_pct:.2f}%)."
        ),
        "human": (
            f"The South-West (Cork region) has a pure-play concentration of {r_pct:.2f}% "
            f"({region_ded} dedicated out of {region_total} total offices, Table 3.2, p.{29}). "
            f"The national average is {n_pct:.2f}% ({nat_ded} of {nat_total}). "
            f"Cork is {abs(diff):.2f} percentage points {direction} the national average."
        ),
    }