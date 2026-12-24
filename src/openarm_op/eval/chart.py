"""Outcome chart of a benchmark run: one stacked bar per condition, as a static SVG."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from .metrics import FAILURES

SUCCESS = "#dcdcdc"
COLORS = dict(zip(FAILURES, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
INK, MUTED = "#191919", "#666666"
ON_FILL = {"success": INK, "planning_error": "#0b0b0b"}  # light fills take dark text
LEFT, TOP, WIDTH, BAR, STEP = 190, 84, 600, 26, 44


def outcome_chart(records: list[dict], conditions: list[str], path: Path) -> None:
    height = TOP + STEP * len(conditions) + 8
    total_width = LEFT + WIDTH + 20
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total_width} {height}" '
        f'width="{total_width}" height="{height}" font-family="system-ui, sans-serif" font-size="13">',
        f'<rect width="{total_width}" height="{height}" fill="#ffffff"/>',
        f'<text x="16" y="26" font-size="16" font-weight="600" fill="{INK}">'
        "How episodes ended, by condition</text>",
    ]
    outcomes = ["success", *FAILURES]
    fills = {"success": SUCCESS, **COLORS}
    present = [o for o in outcomes if any((r["failure"] or "success") == o for r in records)]
    x = 16
    for o in present:
        parts.append(f'<rect x="{x}" y="46" width="11" height="11" rx="2" fill="{fills[o]}"/>')
        parts.append(f'<text x="{x + 16}" y="56" fill="{MUTED}">{o.replace("_", " ")}</text>')
        x += 36 + 7.2 * len(o)
    for i, condition in enumerate(conditions):
        rows = [r for r in records if r["condition"] == condition]
        if not rows:
            continue
        y = TOP + STEP * i
        count = Counter(r["failure"] or "success" for r in rows)
        parts.append(
            f'<text x="{LEFT - 12}" y="{y + 18}" text-anchor="end" fill="{INK}">{condition}</text>'
        )
        x = float(LEFT)
        for o in present:
            if not count[o]:
                continue
            w = WIDTH * count[o] / len(rows)
            parts.append(
                f'<rect x="{x:.1f}" y="{y}" width="{w - 2:.1f}" height="{BAR}" rx="2" fill="{fills[o]}"/>'
            )
            parts.append(
                f'<text x="{x + w / 2 - 1:.1f}" y="{y + 18}" text-anchor="middle" '
                f'fill="{ON_FILL.get(o, "#ffffff")}">{count[o]}</text>'
            )
            x += w
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n")
