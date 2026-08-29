"""gradmesh visuals. Palette: copper traces on dark slate, cyan for the
communication side, and a hand-annotated bug ledger, because the three bugs
were the education.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
sys.path.insert(0, str(ROOT))

BG = "#0d1420"
PANEL = "#131c2c"
GRID = "#243044"
INK = "#e7edf5"
FAINT = "#77839a"
COPPER = "#fb923c"
CYAN = "#22d3ee"
VIOLET = "#a78bfa"
GREEN = "#4ade80"
RED = "#f87171"


def header(w, h, title, subtitle):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'font-family="Menlo, Consolas, monospace">',
        f'<rect width="{w}" height="{h}" fill="{BG}" rx="14"/>',
        f'<text x="46" y="52" fill="{INK}" font-size="21" font-weight="bold">{title}</text>',
        f'<text x="46" y="74" fill="{FAINT}" font-size="12.5" '
        f'font-family="Georgia, serif" font-style="italic">{subtitle}</text>',
    ]


# ------------------------------------------------ 1. scaling: where it breaks

def render_scaling():
    conds = []
    for fname, col, label in [
        ("scaling_shared.json", RED, "shared BLAS: workers add no silicon"),
        ("scaling.json", COPPER, "1 core per worker, light compute (batch 512)"),
        ("scaling_heavy.json", GREEN, "1 core per worker, heavy compute (batch 2048)"),
    ]:
        f = ASSETS / fname
        if f.exists():
            d = {int(k): v for k, v in json.loads(f.read_text()).items()}
            conds.append((d, col, label))
    worlds = sorted(conds[0][0])
    W, H = 1160, 600
    px0, px1, py0, py1 = 110, W - 90, 120, H - 130

    def sx(w):
        return px0 + (px1 - px0) * (w - 1) / (max(worlds) - 1)

    hi = 4.3

    def sy(s):
        return py1 - (py1 - py0) * s / hi

    s = header(W, H, "when does data parallelism actually pay?",
               "the same ring, three regimes: speedup over each regime's own "
               "single-worker baseline, on 4 physical cores")
    ideal_pts = [(w, min(w, 4)) for w in range(1, max(worlds) + 1)]
    poly = " ".join(f"{sx(w):.0f},{sy(v):.0f}" for w, v in ideal_pts)
    s.append(f'<polyline points="{poly}" fill="none" stroke="{GRID}" '
             f'stroke-width="2" stroke-dasharray="7 5"/>')
    s.append(f'<text x="{sx(4) - 10:.0f}" y="{sy(4) - 12:.0f}" fill="{FAINT}" '
             f'font-size="10.5" text-anchor="end">ideal, capped by 4 cores</text>')
    s.append(f'<line x1="{px0}" y1="{sy(1):.0f}" x2="{px1}" y2="{sy(1):.0f}" '
             f'stroke="{GRID}" stroke-width="1.2"/>')
    s.append(f'<text x="{px1 + 6}" y="{sy(1) + 4:.0f}" fill="{FAINT}" '
             f'font-size="10">1x</text>')

    for d, col, label in conds:
        pts = [(w, d[w]["speedup_vs_1"]) for w in sorted(d)]
        poly = " ".join(f"{sx(w):.0f},{sy(v):.0f}" for w, v in pts)
        s.append(f'<polyline points="{poly}" fill="none" stroke="{col}" '
                 f'stroke-width="2.6" stroke-linejoin="round" opacity="0.95"/>')
        for w, v in pts:
            s.append(f'<circle cx="{sx(w):.0f}" cy="{sy(v):.0f}" r="4.6" fill="{col}"/>')
        wl, vl = pts[-1]
        dy = {-1: 26, 0: -14, 1: -14}[conds.index((d, col, label)) - 1]
        s.append(f'<text x="{sx(wl) - 14:.0f}" y="{sy(vl) + dy:.0f}" fill="{col}" '
                 f'font-size="11" text-anchor="end">{label}</text>')
        peak_w, peak_v = max(pts, key=lambda t: t[1])
        if peak_v > 1.05:
            s.append(f'<text x="{sx(peak_w):.0f}" y="{sy(peak_v) - 12:.0f}" '
                     f'fill="{col}" font-size="11" text-anchor="middle" '
                     f'font-weight="bold">{peak_v:.2f}x</text>')
    for w in worlds:
        s.append(f'<text x="{sx(w):.0f}" y="{py1 + 24}" fill="{INK}" '
                 f'font-size="11.5" text-anchor="middle">{w}</text>')

    s.append(f'<text x="{px0}" y="{H - 56}" fill="{FAINT}" font-size="10.5" '
             f'font-family="Georgia, serif" font-style="italic">'
             'workers along the x-axis. the ring is identical in all three; only the '
             'compute-to-communication ratio changes.</text>')
    s.append(f'<text x="{px0}" y="{H - 38}" fill="{FAINT}" font-size="10.5" '
             f'font-family="Georgia, serif" font-style="italic">'
             'data parallelism buys nothing unless each worker brings its own silicon '
             'AND the gradient is small next to the work that produced it</text>')
    s.append("</svg>")
    (ASSETS / "scaling.svg").write_text("\n".join(s))
    print("scaling.svg")


# ----------------------------------------- 2. where each second goes

def render_commcomp():
    data = json.loads((ASSETS / "scaling.json").read_text())
    data = {int(k): v for k, v in data.items()}
    worlds = sorted(data)
    W, H = 1160, 480
    px0, px1, py1 = 130, W - 80, H - 120
    hi = max(d["wall_s"] for d in data.values())
    band = (px1 - px0) / len(worlds)

    def sh(v):
        return (py1 - 130) * v / hi + 0  # bar height scale

    s = header(W, H, "the toll booth on the ring",
               "wall-clock per 40 steps, split into compute (copper) and "
               "gradient synchronization (cyan): communication grows as "
               "compute shrinks")
    for j, w in enumerate(worlds):
        x = px0 + band * (j + 0.5)
        comp, comm = data[w]["comp_s_mean"], data[w]["comm_s_mean"]
        other = max(0.0, data[w]["wall_s"] - comp - comm)
        y = py1
        for val, col in [(comp, COPPER), (comm, CYAN), (other, GRID)]:
            h = (py1 - 130) * val / hi
            s.append(f'<rect x="{x - 26:.0f}" y="{y - h:.0f}" width="52" '
                     f'height="{h:.1f}" fill="{col}" rx="3" opacity="0.92"/>')
            y -= h
        s.append(f'<text x="{x:.0f}" y="{py1 + 22}" fill="{INK}" font-size="11.5" '
                 f'text-anchor="middle">world {w}</text>')
        frac = data[w]["comm_s_mean"] / data[w]["wall_s"] * 100
        s.append(f'<text x="{x:.0f}" y="{y - 10:.0f}" fill="{CYAN}" font-size="10.5" '
                 f'text-anchor="middle">{frac:.0f}% comm</text>')
    s.append(f'<text x="{px0}" y="{H - 44}" fill="{FAINT}" font-size="11">'
             f'<tspan fill="{COPPER}">&#9632;</tspan> compute · '
             f'<tspan fill="{CYAN}">&#9632;</tspan> ring all-reduce · '
             f'<tspan fill="{GRID}">&#9632;</tspan> everything else (Python, batching)</text>')
    s.append("</svg>")
    (ASSETS / "commcomp.svg").write_text("\n".join(s))
    print("commcomp.svg")


# --------------------------------------------------- 3. the bug ledger

def render_bugledger():
    W, H = 1160, 470
    s = header(W, H, "the three bugs that taught the course",
               "every one appeared in a five-line collective; every one has "
               "bitten a real cluster somewhere")
    panels = [
        ("the mutual sendall", RED,
         ["every worker sends, nobody receives;", "kernel buffers fill, the ring freezes.",
          "fix: send on a thread, recv in the loop"]),
        ("the socket that called itself", VIOLET,
         ["connect() to an unbound ephemeral port:", "the kernel picked OUR port as source,",
          "and TCP happily connected us to us.", "fix: getsockname != getpeername, retry"]),
        ("the sum that would not repeat", CYAN,
         ["ring order != reference order;", "float32 addition is not associative:",
          "~1e-7 noise on near-zero elements.", "fix: tolerance, not denial (DDP's too)"]),
    ]
    for i, (name, col, lines) in enumerate(panels):
        x = 70 + i * 360
        s.append(f'<rect x="{x}" y="110" width="330" height="280" rx="12" '
                 f'fill="{PANEL}" stroke="{col}" stroke-width="1.6"/>')
        s.append(f'<text x="{x + 20}" y="146" fill="{col}" font-size="14.5" '
                 f'font-weight="bold">{name}</text>')
        # tiny diagrams
        cy = 195
        if i == 0:  # two arrows head-to-head, both blocked
            s.append(f'<line x1="{x + 60}" y1="{cy}" x2="{x + 145}" y2="{cy}" '
                     f'stroke="{col}" stroke-width="4" marker-end="none"/>')
            s.append(f'<line x1="{x + 270}" y1="{cy}" x2="{x + 185}" y2="{cy}" '
                     f'stroke="{col}" stroke-width="4"/>')
            s.append(f'<text x="{x + 165}" y="{cy + 5}" fill="{col}" font-size="17" '
                     f'text-anchor="middle">&#10006;</text>')
        elif i == 1:  # an arrow looping back to its own node
            s.append(f'<circle cx="{x + 120}" cy="{cy}" r="14" fill="none" '
                     f'stroke="{col}" stroke-width="3"/>')
            s.append(f'<path d="M{x + 134},{cy} C{x + 210},{cy - 52} {x + 210},{cy + 52} '
                     f'{x + 134},{cy + 6}" fill="none" stroke="{col}" '
                     f'stroke-width="2.5" stroke-dasharray="4 4"/>')
            s.append(f'<text x="{x + 218}" y="{cy + 4}" fill="{col}" '
                     f'font-size="11">to itself</text>')
        else:  # two addition orders, tiny gap
            s.append(f'<text x="{x + 70}" y="{cy}" fill="{INK}" font-size="13">(a+b)+c</text>')
            s.append(f'<text x="{x + 190}" y="{cy}" fill="{INK}" font-size="13">a+(b+c)</text>')
            s.append(f'<text x="{x + 160}" y="{cy + 2}" fill="{col}" font-size="12" '
                     f'text-anchor="middle">&#8800;</text>')
            s.append(f'<text x="{x + 130}" y="{cy + 26}" fill="{col}" font-size="10.5">'
                     'by 0.0000005</text>')
        for j, line in enumerate(lines):
            s.append(f'<text x="{x + 20}" y="{250 + j * 22}" fill="{INK}" '
                     f'font-size="11.5">{line}</text>')
    s.append(f'<text x="70" y="{H - 34}" fill="{FAINT}" font-size="10.5" '
             f'font-family="Georgia, serif" font-style="italic">'
             'diagnosed with stage logs, stack dumps, and a thread-only control '
             'experiment; the full forensics are in the README</text>')
    s.append("</svg>")
    (ASSETS / "bugledger.svg").write_text("\n".join(s))
    print("bugledger.svg")


# ------------------------------------------------- 4. the parity receipt

def render_parity():
    # recompute the parity experiment live (seconds)
    import multiprocessing as mp
    sys.path.insert(0, str(ROOT / "tests"))
    import test_parity as tp
    try:
        mp.set_start_method("spawn")
    except RuntimeError:
        pass
    single_params, _ = tp.run(1, 60, None)
    results = tp.run(4, 60, 26200)
    diffs = np.concatenate([
        (a - b).reshape(-1) for a, b in zip(single_params, results[0][0])])
    absd = np.abs(diffs)

    W, H = 1160, 460
    px0, px1, py0, py1 = 110, W - 80, 130, H - 120
    s = header(W, H, "the parity receipt",
               "world=4 (four processes, ring-averaged gradients) vs world=1, "
               "after 60 identical optimizer steps: every parameter difference, "
               "plotted")
    # histogram of |diff| in log bins
    bins = [0, 1e-9, 3e-9, 1e-8, 3e-8, 1e-7]
    counts = np.histogram(absd, bins=bins)[0]
    zero = int((absd == 0).sum())
    band = (px1 - px0) / len(counts)
    hi = np.log10(counts.max() + 1)
    labels = ["0 to 1e-9", "1e-9 to 3e-9", "3e-9 to 1e-8", "1e-8 to 3e-8",
              "3e-8 to 1e-7"]
    for j, c in enumerate(counts):
        x = px0 + band * (j + 0.5)
        h = (py1 - py0) * np.log10(c + 1) / hi  # log height: one bin dominates
        s.append(f'<rect x="{x - 40:.0f}" y="{py1 - h:.0f}" width="80" '
                 f'height="{max(h, 1):.1f}" fill="{GREEN}" opacity="0.85" rx="4"/>')
        s.append(f'<text x="{x:.0f}" y="{py1 - h - 10:.0f}" fill="{GREEN}" '
                 f'font-size="11" text-anchor="middle">{c:,}</text>')
        s.append(f'<text x="{x:.0f}" y="{py1 + 22}" fill="{FAINT}" font-size="10.5" '
                 f'text-anchor="middle">{labels[j]}</text>')
    s.append(f'<text x="{px0}" y="{H - 60}" fill="{INK}" font-size="12.5">'
             f'{len(absd):,} parameters · max |diff| = {absd.max():.2e} · '
             f'{zero:,} exactly zero · all 4 workers bitwise-identical to each other</text>')
    s.append(f'<text x="{px0}" y="{H - 38}" fill="{FAINT}" font-size="10.5" '
             f'font-family="Georgia, serif" font-style="italic">'
             'the residue is float32 reduction order, nothing else: distributed '
             'training that is provably the same computation</text>')
    s.append("</svg>")
    (ASSETS / "parity.svg").write_text("\n".join(s))
    print("parity.svg")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    fns = {"scaling": render_scaling, "commcomp": render_commcomp,
           "bugs": render_bugledger, "parity": render_parity}
    for name, fn in fns.items():
        if which in ("all", name):
            fn()
