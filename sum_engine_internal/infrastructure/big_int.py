"""Large-integer helpers shared by the MCP server and the CLI's bundle checks.

A bundle's state integer is the LCM of its axioms' primes. These helpers keep
rebuilding and parsing it from growing with the square of the axiom count.
"""

from __future__ import annotations


def product_of(values) -> int:
    """The product of values, multiplied in pairwise rounds (balanced, so no
    single huge operand grows with every factor)."""
    vals = list(values)
    while len(vals) > 1:
        vals = [vals[i] * vals[i + 1] if i + 1 < len(vals) else vals[i]
                for i in range(0, len(vals), 2)]
    return vals[0] if vals else 1


def decimal_to_int(text: str) -> int:
    """int(text) for a state_integer. Before Python 3.12, int() converts a long
    decimal string in one call whose time grows with the square of its length
    and holds the GIL throughout, which stalls the event loop even from a
    worker thread. So a long value, after surrounding whitespace and one sign,
    must be ASCII digits, and is converted in balanced halves; any other long
    spelling (underscores, other scripts' digits) raises ValueError. A value of
    up to 4096 characters goes to int() unchanged."""
    digits = text.strip()
    sign = -1 if digits[:1] == "-" else 1
    if digits[:1] in ("+", "-"):
        digits = digits[1:]
    if len(digits) <= 4096:
        return int(text)
    if not (digits.isascii() and digits.isdigit()):
        raise ValueError("a long state_integer must be ASCII digits")
    text = digits
    powers: dict[int, int] = {}

    def convert(lo: int, hi: int) -> int:
        if hi - lo <= 4096:
            return int(text[lo:hi])
        mid = (lo + hi) // 2
        if hi - mid not in powers:
            powers[hi - mid] = 10 ** (hi - mid)
        return convert(lo, mid) * powers[hi - mid] + convert(mid, hi)

    return sign * convert(0, len(text))
