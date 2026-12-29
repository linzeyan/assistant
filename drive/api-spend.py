#!/usr/bin/env python3
"""Sum what the assistant's Anthropic backend spent, from its server logs.

Reads the per-call lines AnthropicModelService logs —
  anthropic: model=M stop=S in=N cache_read=N cache_write=N out=N
— and prices them. Cache writes are priced at the 1-hour TTL rate (2x input), which is what
the backend requests. Prices are first-party list prices as of 2026-12; a model missing from
PRICES is reported as unpriced rather than guessed.

Usage:  python3 api-spend.py LOG [LOG ...]        (exit 0; prints per-model and total USD)
        python3 api-spend.py --budget 100 LOG...  (exit 3 once the total reaches the budget)
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict

# USD per million tokens: input, output, cache read.
PRICES = {
    "claude-opus-5-6": (4.00, 20.00, 0.20),
    "claude-sonnet-5-6": (2.00, 10.00, 0.10),
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 0.20),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    "claude-opus-4-8": (5.00, 25.00, 0.50),
    "claude-opus-5": (5.00, 25.00, 0.50),
}
LINE = re.compile(
    r"anthropic: model=(\S+) stop=\S+ in=(\d+) cache_read=(\d+) cache_write=(\d+) out=(\d+)"
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--budget", type=float)
    args = ap.parse_args()

    tot = defaultdict(lambda: [0, 0, 0, 0, 0])  # calls, in, read, write, out
    for path in args.logs:
        try:
            text = open(path, errors="replace").read()
        except OSError as exc:
            print(f"skip {path}: {exc}", file=sys.stderr)
            continue
        for m in LINE.finditer(text):
            t = tot[m.group(1)]
            t[0] += 1
            for i, v in enumerate(m.groups()[1:], start=1):
                t[i] += int(v)

    grand = 0.0
    for model, (calls, inp, read, write, out) in sorted(tot.items()):
        price = PRICES.get(model)
        if price is None:
            print(f"{model:20s} calls={calls} UNPRICED in={inp} read={read} write={write} out={out}")
            continue
        p_in, p_out, p_read = price
        usd = (inp * p_in + write * p_in * 2 + read * p_read + out * p_out) / 1e6
        grand += usd
        print(
            f"{model:20s} calls={calls:4d} in={inp:>9,} cache_read={read:>11,} "
            f"cache_write={write:>10,} out={out:>9,}  ${usd:8.2f}"
        )
    print(f"{'TOTAL':20s} ${grand:.2f}")
    if args.budget is not None and grand >= args.budget:
        print(f"BUDGET REACHED: ${grand:.2f} >= ${args.budget:.2f}")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
