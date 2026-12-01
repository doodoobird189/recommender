"""Render evaluation charts from reports/metrics.json as light and dark SVGs.

Standard library only, so it runs without the training dependencies:

    python scripts/plot_results.py

Writes docs/results/{models,blend}-{light,dark}.svg.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METRICS = ROOT / "reports" / "metrics.json"
OUT = ROOT / "docs" / "results"

THEMES = {
    "light": {
        "surface": "#ffffff",
        "text": "#191919",
        "muted": "#666666",
        "grid": "#e6e6e6",
        "axis": "#bdbdbd",
        "neutral": "#c3c9d2",
        "s1": "#257de0",  # blue
        "s2": "#f47230",  # orange
    },
    "dark": {
        "surface": "#0d1117",
        "text": "#efefef",
        "muted": "#9c9c9c",
        "grid": "#262c36",
        "axis": "#4a515c",
        "neutral": "#4a5568",
        "s1": "#338ced",
        "s2": "#e76624",
    },
}

FONT = "font-family=\"Inter, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif\""
W, H = 760, 380


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def svg_open(t: dict, title: str, subtitle: str, desc: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'role="img" aria-labelledby="t d" {FONT}>',
        f'<title id="t">{esc(title)}</title><desc id="d">{esc(desc)}</desc>',
        f'<rect width="{W}" height="{H}" rx="12" fill="{t["surface"]}"/>',
        f'<text x="24" y="36" font-size="17" font-weight="600" '
        f'fill="{t["text"]}">{esc(title)}</text>',
        f'<text x="24" y="58" font-size="13" fill="{t["muted"]}">{esc(subtitle)}</text>',
    ]


def bar_path(x0: float, y: float, w: float, h: float, r: float = 4) -> str:
    """Bar anchored square at x0, rounded at the data end."""
    r = min(r, w, h / 2)
    return (
        f"M{x0:.1f},{y:.1f} H{x0 + w - r:.1f} Q{x0 + w:.1f},{y:.1f} {x0 + w:.1f},{y + r:.1f} "
        f"V{y + h - r:.1f} Q{x0 + w:.1f},{y + h:.1f} {x0 + w - r:.1f},{y + h:.1f} H{x0:.1f} Z"
    )


def models_chart(m: dict, t: dict) -> str:
    tm = m["splits"]["temporal"]["models"]
    served = f"Hybrid (cf={m['selected_cf_weight']})"
    rows = [
        (f"Hybrid (served, cf = {m['selected_cf_weight']})", tm[served]["ndcg@10"], True),
        ("Popularity, last 12 months", tm["Popularity (last 12 months)"]["ndcg@10"], False),
        ("ALS only", tm["ALS"]["ndcg@10"], False),
        ("Content only (tag genome)", tm["Content (genome)"]["ndcg@10"], False),
        ("Popularity, all-time", tm["Popularity (all-time)"]["ndcg@10"], False),
    ]
    rows.sort(key=lambda r: -r[1])
    hy, als = tm[served]["ndcg@10"], tm["ALS"]["ndcg@10"]
    lift = (hy / als - 1) * 100

    x0, x1, top, bh, gap = 230, W - 70, 92, 30, 18
    xmax = 0.25
    sx = lambda v: x0 + (x1 - x0) * v / xmax  # noqa: E731

    out = svg_open(
        t,
        "The served hybrid beats every baseline on future ratings",
        f"NDCG@10 on the temporal split "
        f"(train before {m['splits']['temporal']['cutoff']}, test after), "
        f"5,000 users",
        f"Hybrid NDCG@10 {hy:.3f}, {lift:.0f}% above ALS only ({als:.3f}). "
        + "; ".join(f"{n}: {v:.3f}" for n, v, _ in rows),
    )
    ybottom = top + len(rows) * (bh + gap) - gap
    for g in (0, 0.05, 0.10, 0.15, 0.20, 0.25):
        x = sx(g)
        out.append(
            f'<line x1="{x:.1f}" y1="{top - 8}" x2="{x:.1f}" y2="{ybottom + 8}" '
            f'stroke="{t["axis"] if g == 0 else t["grid"]}" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{x:.1f}" y="{ybottom + 28}" font-size="12" fill="{t["muted"]}" '
            f'text-anchor="middle">{g:.2f}</text>'
        )
    for i, (name, v, hi) in enumerate(rows):
        y = top + i * (bh + gap)
        fill = t["s1"] if hi else t["neutral"]
        out.append(f'<path d="{bar_path(x0, y, sx(v) - x0, bh)}" fill="{fill}"/>')
        out.append(
            f'<text x="{x0 - 12}" y="{y + bh / 2 + 4.5}" font-size="13" text-anchor="end" '
            f'fill="{t["text"]}" font-weight="{600 if hi else 400}">{esc(name)}</text>'
        )
        out.append(
            f'<text x="{sx(v) + 8:.1f}" y="{y + bh / 2 + 4.5}" font-size="13" '
            f'fill="{t["text"]}" font-weight="{600 if hi else 400}">{v:.3f}</text>'
        )
    out.append("</svg>")
    return "\n".join(out)


def blend_chart(m: dict, t: dict) -> str:
    weights = [0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9]

    def series(split: str) -> list[tuple[float, float]]:
        ms = m["splits"][split]["models"]
        pts = [(0.0, ms["Content (genome)"]["ndcg@10"])]
        pts += [(w, ms[f"Hybrid (cf={w})"]["ndcg@10"]) for w in weights]
        pts.append((1.0, ms["ALS"]["ndcg@10"]))
        return pts

    rnd, tmp = series("random"), series("temporal")
    sel = m["selected_cf_weight"]
    trending = m["splits"]["temporal"]["models"]["Popularity (last 12 months)"]["ndcg@10"]

    x0, x1, y0, y1 = 70, W - 140, H - 70, 96  # y0 = bottom, y1 = top
    ymax = 0.35
    sx = lambda v: x0 + (x1 - x0) * v  # noqa: E731
    sy = lambda v: y0 - (y0 - y1) * v / ymax  # noqa: E731

    out = svg_open(
        t,
        "Which blend wins depends on how you split the data",
        "NDCG@10 by blend weight. Random splits reward pure CF; "
        "predicting the future rewards the blend",
        f"Temporal split peaks at cf = {sel} (NDCG@10 {dict(tmp)[sel]:.3f}); random split rises "
        f"towards ALS only ({rnd[-1][1]:.3f}).",
    )
    # Legend (two series).
    lx = x0
    for label, col in (
        ("Temporal split (train on past, test on future)", t["s1"]),
        ("Random split", t["s2"]),
    ):
        out.append(
            f'<line x1="{lx}" y1="78" x2="{lx + 18}" y2="78" stroke="{col}" stroke-width="2.5"/>'
        )
        out.append(
            f'<circle cx="{lx + 9}" cy="78" r="4" fill="{col}" '
            f'stroke="{t["surface"]}" stroke-width="2"/>'
        )
        out.append(
            f'<text x="{lx + 26}" y="82" font-size="12" fill="{t["text"]}">{esc(label)}</text>'
        )
        lx += 26 + len(label) * 6.6 + 24
    # Grid + y axis.
    for g in (0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35):
        y = sy(g)
        out.append(
            f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" '
            f'stroke="{t["axis"] if g == 0 else t["grid"]}" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{x0 - 10}" y="{y + 4:.1f}" font-size="12" fill="{t["muted"]}" '
            f'text-anchor="end">{g:.2f}</text>'
        )
    # X ticks.
    for v, lab in (
        (0, "0  content only"),
        (0.25, "0.25"),
        (0.5, "0.5"),
        (0.75, "0.75"),
        (1, "1  ALS only"),
    ):
        anchor = "start" if v == 0 else "end" if v == 1 else "middle"
        out.append(
            f'<text x="{sx(v):.1f}" y="{y0 + 22}" font-size="12" fill="{t["muted"]}" '
            f'text-anchor="{anchor}">{lab}</text>'
        )
    out.append(
        f'<text x="{(x0 + x1) / 2:.1f}" y="{y0 + 46}" font-size="12" fill="{t["muted"]}" '
        f'text-anchor="middle">CF weight in the blend</text>'
    )
    # Trending-popularity reference (temporal).
    yt = sy(trending)
    out.append(
        f'<line x1="{x0}" y1="{yt:.1f}" x2="{x1}" y2="{yt:.1f}" stroke="{t["muted"]}" '
        f'stroke-width="1.2" stroke-dasharray="4 4"/>'
    )
    out.append(
        f'<text x="{x1 + 8}" y="{yt - 18:.1f}" font-size="11" fill="{t["muted"]}">'
        f"Trending popularity</text>"
        f'<text x="{x1 + 8}" y="{yt - 5:.1f}" font-size="11" fill="{t["muted"]}">'
        f"(temporal) {trending:.3f}</text>"
    )
    # Served weight marker.
    xs = sx(sel)
    out.append(
        f'<line x1="{xs:.1f}" y1="{sy(0.272):.1f}" x2="{xs:.1f}" y2="{y0}" stroke="{t["axis"]}" '
        f'stroke-width="1" stroke-dasharray="2 3"/>'
    )
    # Lines.
    for pts, col, label in ((rnd, t["s2"], "Random"), (tmp, t["s1"], "Temporal")):
        d = " ".join(
            f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(pts)
        )
        out.append(
            f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2.5" stroke-linejoin="round"/>'
        )
        for x, y in pts:
            r = 5.5 if x == sel and label == "Temporal" else 4
            out.append(
                f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="{r}" fill="{col}" '
                f'stroke="{t["surface"]}" stroke-width="2"><title>{label} split, cf = {x:g}: '
                f"NDCG@10 {y:.3f}</title></circle>"
            )
        ex, ey = pts[-1]
        dy = 16 if label == "Temporal" else 4
        out.append(
            f'<text x="{sx(ex) + 10:.1f}" y="{sy(ey) + dy:.1f}" font-size="12" font-weight="600" '
            f'fill="{t["text"]}">{label} {ey:.3f}</text>'
        )
    # Annotate the served point.
    ty = dict(tmp)[sel]
    out.append(
        f'<text x="{xs:.1f}" y="{sy(0.305):.1f}" font-size="12" font-weight="600" '
        f'text-anchor="middle" '
        f'fill="{t["text"]}">Served: cf = {sel}</text>'
        f'<text x="{xs:.1f}" y="{sy(0.282):.1f}" font-size="12" text-anchor="middle" '
        f'fill="{t["text"]}">NDCG@10 {ty:.3f}</text>'
    )
    out.append("</svg>")
    return "\n".join(out)


def main() -> None:
    m = json.loads(METRICS.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    for theme, t in THEMES.items():
        (OUT / f"models-{theme}.svg").write_text(models_chart(m, t))
        (OUT / f"blend-{theme}.svg").write_text(blend_chart(m, t))
    print(f"wrote {sorted(p.name for p in OUT.glob('*.svg'))}")


if __name__ == "__main__":
    main()
