"""Small SVG charts for the case studies, colored by CSS variables for light and dark mode.

Each chart comes with a table of its data, and its marks show their values on hover.
"""

import html
import math

from IPython.display import HTML

_STYLE = """
<style>
.viz-figure {
  --ink: #0b0b0b; --ink2: #52514e; --muted: #898781; --grid: #e1e0d9; --base: #c3c2b7;
  --s1: #2a78d6; --s2: #eb6834; --tip-bg: #0b0b0b; --tip-ink: #ffffff;
  --q0: #cde2fb; --q1: #9ec5f4; --q2: #86b6ef; --q3: #6da7ec; --q4: #3987e5;
  --q5: #2a78d6; --q6: #256abf; --q7: #184f95; --q8: #0d366b;
  margin: 1.2rem 0 0.4rem;
}
body.quarto-dark .viz-figure, body.quarto-dark .viz-tip {
  --ink: #ffffff; --ink2: #c3c2b7; --muted: #898781; --grid: #2c2c2a; --base: #383835;
  --s1: #3987e5; --s2: #d95926; --tip-bg: #ffffff; --tip-ink: #0b0b0b;
  --q0: #0d366b; --q1: #104281; --q2: #184f95; --q3: #1c5cab; --q4: #256abf;
  --q5: #3987e5; --q6: #6da7ec; --q7: #9ec5f4; --q8: #cde2fb;
}
.viz-figure figcaption { font-weight: 600; color: var(--ink); margin-bottom: 0.3rem; }
.viz { width: 100%; height: auto; display: block; }
.viz text { font-size: 12px; }
.viz .viz-label { fill: var(--ink2); }
.viz .viz-tick, .viz .viz-axis { fill: var(--muted); font-size: 11px; }
.viz .viz-value { fill: var(--ink2); font-size: 11px; }
.viz .viz-direct { fill: var(--ink2); font-size: 11px; font-weight: 600; }
.viz .viz-grid { stroke: var(--grid); stroke-width: 1; }
.viz .viz-baseline { stroke: var(--base); stroke-width: 1; }
.viz .viz-link { stroke: var(--base); stroke-width: 2; }
.viz .viz-dot { stroke: var(--bs-body-bg, #ffffff); stroke-width: 2; }
.viz .viz-bar { fill: var(--s1); }
.viz .viz-hit { fill: transparent; }
.viz .viz-cell:hover { stroke: var(--ink); stroke-width: 1.5; }
.viz .viz-bracket { stroke: var(--base); stroke-width: 2; }
.viz-legend {
  display: flex; gap: 1.2rem; font-size: 0.85rem; color: var(--ink2); margin: 0.2rem 0;
}
.viz-key { display: inline-flex; align-items: center; gap: 0.4rem; }
.viz-swatch { width: 12px; height: 12px; border-radius: 50%; display: inline-block; }
.viz-tip {
  --tip-bg: #0b0b0b; --tip-ink: #ffffff;
  position: fixed; pointer-events: none; z-index: 1000; display: none;
  background: var(--tip-bg); color: var(--tip-ink); font-size: 0.8rem; line-height: 1.35;
  padding: 0.4rem 0.6rem; border-radius: 6px; white-space: pre-line; max-width: 320px;
}
details.viz-table { margin: 0.2rem 0 1.2rem; font-size: 0.85rem; }
details.viz-table summary { color: var(--bs-secondary-color, #898781); cursor: pointer; }
details.viz-table table { margin-top: 0.5rem; border-collapse: collapse; }
details.viz-table td, details.viz-table th {
  padding: 0.15rem 0.7rem; border-bottom: 1px solid var(--bs-border-color, #e1e0d9);
}
</style>
"""

# One tooltip for the page, shared by every chart on it
_SCRIPT = """
<script>
(function () {
  if (window.vizTip) return;
  const tip = document.createElement("div");
  tip.className = "viz-tip";
  tip.setAttribute("role", "tooltip");
  document.body.appendChild(tip);
  window.vizTip = tip;
  document.addEventListener("mouseover", (e) => {
    const el = e.target.closest && e.target.closest("[data-tip]");
    if (!el) return;
    tip.textContent = el.getAttribute("data-tip");
    tip.style.display = "block";
  });
  document.addEventListener("mousemove", (e) => {
    if (tip.style.display !== "block") return;
    const pad = 14, w = tip.offsetWidth, h = tip.offsetHeight;
    let x = e.clientX + pad, y = e.clientY + pad;
    if (x + w > window.innerWidth - 8) x = e.clientX - w - pad;
    if (y + h > window.innerHeight - 8) y = e.clientY - h - pad;
    tip.style.left = x + "px";
    tip.style.top = y + "px";
  });
  document.addEventListener("mouseout", (e) => {
    const el = e.target.closest && e.target.closest("[data-tip]");
    if (el && !el.contains(e.relatedTarget)) tip.style.display = "none";
  });
})();
</script>
"""


def _esc(text):
    return html.escape(str(text), quote=True)


def _ticks(lo, hi, n=5):
    span = hi - lo
    step = 10 ** math.floor(math.log10(span / n))
    for m in (1, 2, 2.5, 5, 10):
        if span / (step * m) <= n:
            step *= m
            break
    start = math.floor(lo / step) * step
    ticks, t = [], start
    while t <= hi + 1e-9:
        if t >= lo - 1e-9:
            ticks.append(round(t, 10))
        t += step
    return ticks


def _fmt(v, digits=1):
    return f"{v:,.{digits}f}" if isinstance(v, float) else f"{v:,}"


def table(headers, rows, caption="Show the data as a table"):
    head = "".join(f"<th>{_esc(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{_esc(c)}</td>" for c in row) + "</tr>" for row in rows)
    return (
        f'<details class="viz-table"><summary>{_esc(caption)}</summary>'
        f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></details>"
    )


def _legend(items):
    keys = "".join(
        f'<span class="viz-key"><span class="viz-swatch" style="background:var({var})"></span>'
        f"{_esc(label)}</span>"
        for label, var in items
    )
    return f'<div class="viz-legend">{keys}</div>'


def _hbar_path(x0, x1, y, h, r=4):
    r = min(r, (x1 - x0) / 2, h / 2)
    if x1 - x0 <= 0:
        return ""
    return (
        f"M{x0:.1f},{y:.1f}H{x1 - r:.1f}A{r},{r} 0 0 1 {x1:.1f},{y + r:.1f}"
        f"V{y + h - r:.1f}A{r},{r} 0 0 1 {x1 - r:.1f},{y + h:.1f}H{x0:.1f}Z"
    )


def dumbbell(rows, series, title, axis, digits=1, width=680):
    """rows: (category, value_a, value_b, tip_a, tip_b); series: two labels."""
    left, right, top, row_h = 170, 40, 34, 40
    height = top + row_h * len(rows) + 36
    values = [v for r in rows for v in r[1:3]]
    lo, hi = min(values), max(values)
    pad = (hi - lo) * 0.15 or 1
    ticks = _ticks(lo - pad, hi + pad)
    lo, hi = min(ticks[0], lo - pad), max(ticks[-1], hi + pad)

    def x(v):
        return left + (v - lo) / (hi - lo) * (width - left - right)

    parts = []
    for t in ticks:
        parts.append(
            f'<line class="viz-grid" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top - 10}" '
            f'y2="{height - 30}"/>'
            f'<text class="viz-tick" x="{x(t):.1f}" y="{height - 12}" text-anchor="middle">'
            f"{_fmt(t, 0 if float(t).is_integer() else 1)}</text>"
        )
    for i, (cat, a, b, tip_a, tip_b) in enumerate(rows):
        y = top + row_h * i + row_h / 2
        parts.append(
            f'<text class="viz-label" x="{left - 14}" y="{y + 4:.1f}" text-anchor="end">'
            f"{_esc(cat)}</text>"
            f'<line class="viz-link" x1="{x(a):.1f}" x2="{x(b):.1f}" y1="{y}" y2="{y}"/>'
        )
        for v, var, tip in ((a, "--s1", tip_a), (b, "--s2", tip_b)):
            parts.append(
                f'<circle class="viz-dot" cx="{x(v):.1f}" cy="{y}" r="6" '
                f'style="fill:var({var})"/>'
                f'<circle class="viz-hit" cx="{x(v):.1f}" cy="{y}" r="13" data-tip="{_esc(tip)}"/>'
            )

    # Direct labels on the first row where each fits on the outer side of its dot
    def fits(row):
        _, a, b = row[:3]
        (lv, ll), (rv, rl) = sorted([(a, series[0]), (b, series[1])])
        return x(lv) + 6 - 6.4 * len(ll) > left and x(rv) - 6 + 6.4 * len(rl) < width - 4

    k = next((i for i, row in enumerate(rows) if fits(row)), None)
    if k is not None:
        _, a, b = rows[k][:3]
        y = top + row_h * k + row_h / 2
        for v, other, label in ((a, b, series[0]), (b, a, series[1])):
            anchor, tx = ("end", x(v) + 6) if v < other else ("start", x(v) - 6)
            parts.append(
                f'<text class="viz-direct" x="{tx:.1f}" y="{y - 13:.1f}" '
                f'text-anchor="{anchor}">{_esc(label)}</text>'
            )
    parts.append(
        f'<text class="viz-axis" x="{width - right}" y="{height}" text-anchor="end">'
        f"{_esc(axis)}</text>"
    )
    svg = (
        f'<svg class="viz" viewBox="0 0 {width} {height + 6}" role="img" '
        f'aria-label="{_esc(title)}">{"".join(parts)}</svg>'
    )
    legend = _legend([(series[0], "--s1"), (series[1], "--s2")])
    caption = f"<figcaption>{_esc(title)}</figcaption>"
    return f'<figure class="viz-figure">{caption}{legend}{svg}</figure>'


def hbar(rows, title, axis, digits=1, left=330, width=720, value_fmt=None):
    """rows: (label, value, tip). One series, ranked as given."""
    right, top, row_h, bar_h = 60, 12, 30, 18
    height = top + row_h * len(rows) + 34
    hi = max(r[1] for r in rows)
    ticks = _ticks(0, hi)
    hi = max(ticks[-1], hi)

    def x(v):
        return left + v / hi * (width - left - right)

    parts = []
    for t in ticks:
        parts.append(
            f'<line class="viz-grid" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top}" '
            f'y2="{height - 30}"/>'
            f'<text class="viz-tick" x="{x(t):.1f}" y="{height - 12}" text-anchor="middle">'
            f"{_fmt(t, 0 if float(t).is_integer() else 1)}</text>"
        )
    for i, (label, v, tip) in enumerate(rows):
        y = top + row_h * i + (row_h - bar_h) / 2
        shown = value_fmt(v) if value_fmt else _fmt(v, digits)
        parts.append(
            f'<text class="viz-label" x="{left - 10}" y="{y + bar_h / 2 + 4:.1f}" '
            f'text-anchor="end">{_esc(label)}</text>'
            f'<path class="viz-bar" d="{_hbar_path(x(0), x(v), y, bar_h)}"/>'
            f'<text class="viz-value" x="{x(v) + 6:.1f}" y="{y + bar_h / 2 + 4:.1f}">'
            f"{_esc(shown)}</text>"
            f'<rect class="viz-hit" x="{left - 4}" y="{y - 4:.1f}" '
            f'width="{width - left - right + 8}" height="{bar_h + 8}" data-tip="{_esc(tip)}"/>'
        )
    parts.append(
        f'<line class="viz-baseline" x1="{x(0)}" x2="{x(0)}" y1="{top}" y2="{height - 30}"/>'
        f'<text class="viz-axis" x="{width - right}" y="{height}" text-anchor="end">'
        f"{_esc(axis)}</text>"
    )
    svg = (
        f'<svg class="viz" viewBox="0 0 {width} {height + 6}" role="img" '
        f'aria-label="{_esc(title)}">{"".join(parts)}</svg>'
    )
    return f'<figure class="viz-figure"><figcaption>{_esc(title)}</figcaption>{svg}</figure>'


def heatmap(items, value, groups, title, legend_label, cell=26, gap=2):
    """items: names in order; value(a, b) -> float in [0, 1]; groups: (name, [items])."""
    left, top = 150, 70
    n = len(items)
    width = left + n * cell + 130
    height = top + n * cell + 64
    parts = []
    group_of = {item: g for g, members in groups for item in members}
    for i, a in enumerate(items):
        y = top + i * cell
        parts.append(
            f'<text class="viz-label" x="{left - 8}" y="{y + cell / 2 + 4:.1f}" '
            f'text-anchor="end">{_esc(a)}</text>'
        )
        xa = left + i * cell + cell / 2
        parts.append(
            f'<text class="viz-label" transform="translate({xa:.1f},{top - 8}) rotate(-55)">'
            f"{_esc(a)}</text>"
        )
        for j, b in enumerate(items):
            v = value(a, b)
            q = min(8, int(v * 9))
            tip = f"{a} and {b}\nsimilarity {v:.2f}\n{group_of[a]} · {group_of[b]}"
            parts.append(
                f'<rect class="viz-cell" x="{left + j * cell + gap / 2:.1f}" '
                f'y="{y + gap / 2:.1f}" width="{cell - gap}" height="{cell - gap}" rx="2" '
                f'style="fill:var(--q{q})" data-tip="{_esc(tip)}"/>'
            )
    # Group brackets on the right
    start = 0
    for name, members in groups:
        y0 = top + start * cell + 3
        y1 = top + (start + len(members)) * cell - 3
        xb = left + n * cell + 8
        parts.append(
            f'<line class="viz-bracket" x1="{xb}" x2="{xb}" y1="{y0}" y2="{y1}"/>'
            f'<text class="viz-label" x="{xb + 8}" y="{(y0 + y1) / 2 + 4:.1f}">{_esc(name)}</text>'
        )
        start += len(members)
    # Ramp legend
    ly = top + n * cell + 22
    steps = "".join(
        f'<rect x="{left + k * 28}" y="{ly}" width="26" height="12" rx="2" '
        f'style="fill:var(--q{k})"/>'
        for k in range(9)
    )
    parts.append(
        steps + f'<text class="viz-tick" x="{left}" y="{ly + 28}">0</text>'
        f'<text class="viz-tick" x="{left + 9 * 28 - 2}" y="{ly + 28}" text-anchor="end">1</text>'
        f'<text class="viz-axis" x="{left + 9 * 28 + 10}" y="{ly + 11}">{_esc(legend_label)}</text>'
    )
    svg = (
        f'<svg class="viz viz-heat" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{_esc(title)}">{"".join(parts)}</svg>'
    )
    return f'<figure class="viz-figure"><figcaption>{_esc(title)}</figcaption>{svg}</figure>'


def show(*parts):
    """A chart and its table, with the styles and the tooltip they use."""
    return HTML(_STYLE + "".join(parts) + _SCRIPT)
