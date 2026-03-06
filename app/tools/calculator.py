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