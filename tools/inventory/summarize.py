#!/usr/bin/env python3
"""Generate status summaries from compat/inventory.csv (README + compat/status_summary.md)."""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "compat" / "inventory.csv"
STATUS_ORDER = [
    "not-researched", "researched", "designed", "implemented", "unit-tested",
    "differential-tested", "fully-validated", "excluded",
]
DONE = {"implemented", "unit-tested", "differential-tested", "fully-validated"}


def main() -> None:
    rows = list(csv.DictReader(CSV_PATH.open()))
    public = [r for r in rows if r["kind"] != "private" and r["status"] != "excluded"
              and r["cpu_supported"] == "true"]
    excluded = [r for r in rows if r not in public]
    private_n = sum(1 for r in rows if r["kind"] == "private")
    accel_n = sum(1 for r in rows if r["cpu_supported"] == "false")
    excluded_status = sum(1 for r in rows if r["status"] == "excluded")

    lines = []
    lines.append("# Compatibility Status Summary")
    lines.append("")
    lines.append("Generated from `compat/inventory.csv` by `tools/inventory/summarize.py`.")
    lines.append("")
    lines.append(f"- Total inventory rows: **{len(rows)}**")
    lines.append(f"- Counted CPU public symbols (tiers 1-3): **{len(public)}**")
    lines.append(f"- Excluded rows: **{excluded_status}** (private/undocumented: {private_n}, accelerator-only: {accel_n})")
    lines.append("")
    by_tier = defaultdict(Counter)
    for r in public:
        by_tier[r["tier"]][r["status"]] += 1
    lines.append("## By tier and status (counted CPU public symbols)")
    lines.append("")
    header = "| Tier | Total | " + " | ".join(STATUS_ORDER) + " | Done (implemented+) |"
    lines.append(header)
    lines.append("|---|---|" + "|".join(["---"] * len(STATUS_ORDER)) + "|---|")
    for tier in sorted(by_tier):
        c = by_tier[tier]
        total = sum(c.values())
        done = sum(c[s] for s in DONE)
        lines.append(f"| {tier} | {total} | " + " | ".join(str(c[s]) for s in STATUS_ORDER)
                     + f" | {done} |")
    lines.append("")
    lines.append("## By module (counted CPU public symbols)")
    lines.append("")
    lines.append("| Module | Total | Researched | Unit tested | Differential tested | Other done |")
    lines.append("|---|---|---|---|---|---|")
    by_mod = defaultdict(Counter)
    for r in public:
        by_mod[r["module"]][r["status"]] += 1
    for mod in sorted(by_mod):
        c = by_mod[mod]
        total = sum(c.values())
        other = sum(c[s] for s in DONE) - c["unit-tested"] - c["differential-tested"]
        lines.append(f"| {mod} | {total} | {c['researched']} | {c['unit-tested']} | "
                     f"{c['differential-tested']} | {other} |")
    lines.append("")
    lines.append("Status ladder: not-researched -> researched -> designed -> implemented -> "
                 "unit-tested -> differential-tested -> fully-validated, or excluded.")
    text = "\n".join(lines) + "\n"
    (ROOT / "compat" / "status_summary.md").write_text(text)

    # Update README block between markers.
    readme = ROOT / "README.md"
    rs = readme.read_text()
    begin = "<!-- BEGIN INVENTORY STATUS -->"
    end = "<!-- END INVENTORY STATUS -->"
    block = begin + "\n" + text + end
    if begin in rs and end in rs:
        pre, rest = rs.split(begin, 1)
        _, post = rest.split(end, 1)
        rs = pre + block + post
    else:
        rs = rs.rstrip() + "\n\n## Status summary (generated from inventory.csv)\n\n" + block + "\n"
    readme.write_text(rs)
    compat = ROOT / "COMPATIBILITY.md"
    cs = compat.read_text()
    cblock = "<!-- BEGIN INVENTORY STATUS -->\n" + text + "<!-- END INVENTORY STATUS -->"
    if "<!-- BEGIN INVENTORY STATUS -->" in cs and "<!-- END INVENTORY STATUS -->" in cs:
        cpre, crest = cs.split("<!-- BEGIN INVENTORY STATUS -->", 1)
        _, cpost = crest.split("<!-- END INVENTORY STATUS -->", 1)
        cs = cpre + cblock + cpost
    else:
        cs = cs.rstrip() + "\n\n## Generated inventory summary\n\n" + cblock + "\n"
    compat.write_text(cs)
    print(f"wrote compat/status_summary.md; counted symbols={len(public)}; "
          f"done={sum(1 for r in public if r['status'] in DONE)}")


if __name__ == "__main__":
    main()
