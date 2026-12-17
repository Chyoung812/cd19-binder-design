"""README 용 그림 두 개를 만든다: 타겟 전처리 전후 비교와 파이프라인 다이어그램."""

import argparse
from pathlib import Path

import gemmi
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).parent
FULL = ROOT / "data" / "target" / "cd19_fmc63.pdb"
TRIM = ROOT / "data" / "target" / "cd19_fmc63_trim.pdb"
HOTSPOTS = [219, 220, 221, 222]
TRIM_RADIUS = 18.0

INK = "#257de0"
ACCENT = "#f47230"
DROPPED = "#c4c4c4"
TEXT = "#191919"
MUTED = "#666666"


def ca_trace(path):
    st = gemmi.read_structure(str(path))
    out = {}
    for res in st[0]["C"]:
        atom = res.find_atom("CA", "*")
        if atom:
            out[res.seqid.num] = np.array([atom.pos.x, atom.pos.y, atom.pos.z])
    return out


def frame(coords, hotspot_centre):
    """시선 방향을 '중심 -> 핫스팟' 축에 수직으로 잡는다.

    그 축을 따라 보면 핫스팟이 한가운데 겹쳐 보여 잘라낸 범위가 깊이 방향으로 숨는다.
    축을 화면 가로로 눕히면 절단이 '한쪽 끝만 남긴 것'으로 그대로 읽힌다.
    """
    pts = np.array(list(coords.values()))
    centre = pts.mean(axis=0)
    x = hotspot_centre - centre
    x /= np.linalg.norm(x)
    rest = pts - centre
    rest = rest - np.outer(rest @ x, x)
    y = np.linalg.svd(rest, full_matrices=False)[2][0]
    y -= (y @ x) * x
    y /= np.linalg.norm(y)
    return centre, x, y


def project(coords, centre, x, y):
    return {n: np.array([(p - centre) @ x, (p - centre) @ y]) for n, p in coords.items()}


def segments(nums):
    runs, start, prev = [], nums[0], nums[0]
    for n in nums[1:]:
        if n != prev + 1:
            runs.append((start, prev))
            start = n
        prev = n
    runs.append((start, prev))
    return runs


def draw_trace(ax, flat, nums, color, lw, z):
    for lo, hi in segments(nums):
        run = [flat[n] for n in range(lo, hi + 1) if n in flat]
        if len(run) > 1:
            arr = np.array(run)
            ax.plot(arr[:, 0], arr[:, 1], color=color, lw=lw, solid_capstyle="round",
                    zorder=z)


def scale_bar(ax, length=10.0):
    xlo, xhi = ax.get_xlim()
    ylo, yhi = ax.get_ylim()
    x0 = xlo + (xhi - xlo) * 0.06
    y0 = ylo + (yhi - ylo) * 0.06
    ax.plot([x0, x0 + length], [y0, y0], color=MUTED, lw=2, solid_capstyle="butt",
            zorder=6)
    ax.text(x0 + length / 2, y0 + (yhi - ylo) * 0.018, f"{length:.0f} A",
            ha="center", va="bottom", color=MUTED, fontsize=8.5)


def target_figure(out_path):
    full, trim = ca_trace(FULL), ca_trace(TRIM)
    kept = set(trim)
    hot = [h for h in HOTSPOTS if h in full]
    centre3 = np.mean([full[h] for h in hot], axis=0)
    centre, x, y = frame(full, centre3)
    flat = project(full, centre, x, y)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 6.0))
    fig.patch.set_facecolor("white")
    nums = sorted(full)

    draw_trace(ax1, flat, nums, DROPPED, 1.6, 2)
    draw_trace(ax1, flat, sorted(kept), INK, 1.8, 3)
    for ax in (ax1, ax2):
        ax.set_facecolor("white")
    draw_trace(ax2, flat, sorted(kept), INK, 2.0, 3)

    gone = np.array([flat[n] for n in nums if n not in kept])
    stay = np.array([flat[n] for n in sorted(kept)])
    ax1.scatter(gone[:, 0], gone[:, 1], s=9, color=DROPPED, zorder=2, linewidths=0)
    ax1.scatter(stay[:, 0], stay[:, 1], s=11, color=INK, zorder=3, linewidths=0)
    ax2.scatter(stay[:, 0], stay[:, 1], s=16, color=INK, zorder=3, linewidths=0)

    hs = np.array([flat[h] for h in hot])
    for ax, size in ((ax1, 70), (ax2, 100)):
        ax.scatter(hs[:, 0], hs[:, 1], s=size, color=ACCENT, edgecolors="white",
                   linewidths=1.4, zorder=5)
        ax.annotate("hotspots C219-C222", (hs[:, 0].mean(), hs[:, 1].max()),
                    xytext=(0, 13), textcoords="offset points", ha="center",
                    color=TEXT, fontsize=9.5, zorder=6)

    pad = 6
    xs = np.array([p[0] for p in flat.values()])
    ys = np.array([p[1] for p in flat.values()])
    for ax in (ax1, ax2):
        ax.set_xlim(xs.min() - pad, xs.max() + pad)
        ax.set_ylim(ys.min() - pad, ys.max() + pad)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        scale_bar(ax)

    ax1.set_title(f"Before - whole chain C, {len(full)} residues",
                  color=TEXT, loc="left", fontsize=12.5, pad=12)
    ax2.set_title(f"After - {len(trim)} residues in "
                  f"{len(segments(sorted(kept)))} segments",
                  color=TEXT, loc="left", fontsize=12.5, pad=12)

    # 범례는 ax2 의 빈 왼쪽에 둔다. ax1 은 어디에 놓아도 트레이스 위로 올라간다.
    ax2.legend(handles=[
        Line2D([], [], color=INK, lw=2.4, label="kept"),
        Line2D([], [], color=DROPPED, lw=2.4, label="removed"),
        Line2D([], [], color=ACCENT, lw=0, marker="o", markersize=8,
               markeredgecolor="white", label="hotspot"),
    ], loc="upper left", frameon=False, fontsize=10, labelcolor=TEXT)

    fig.text(0.012, 0.025,
             f"C-alpha trace of 7URV chain C, both panels in the same projection and "
             f"frame, viewed along the axis from the domain centre to the hotspot "
             f"patch.\nThe cut keeps every residue within {TRIM_RADIUS:.0f} A of a "
             f"hotspot C-alpha, then drops runs shorter than 5 residues. Chain breaks "
             f"are drawn as breaks.",
             color=MUTED, fontsize=9, linespacing=1.5)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.14, wspace=0.04)
    fig.savefig(out_path, dpi=170, facecolor="white")
    plt.close(fig)
    return out_path


STAGES = [
    ("7URV", "CD19 + FMC63 scFv, 3.05 A", "input", None),
    ("prep_target.py", "epitope + hotspots, tags stripped, 18 A crop",
     "local", "cd19_fmc63_trim.pdb"),
    ("RFdiffusion", "10 backbones against C219-C222", "gpu", None),
    ("ProteinMPNN", "2 sequences per backbone (20)", "gpu", None),
    ("AlphaFold2", "refold + complex prediction", "gpu", None),
    ("gate", "pLDDT >= 80 | ipTM >= 0.7 | RMSD < 2 A | hotspot <= 8 A", "gpu", "candidates.csv"),
    ("analyze_results.py", "summary table + figure", "local", "gate_summary.png"),
]

BOX_W, BOX_H, GAP, LEFT, TOP = 400, 58, 30, 196, 34
FONT = ("-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, "
        "Arial, sans-serif")


def esc(s):
    """본문의 <, >, & 를 그대로 두면 XML 이 깨져 뷰어가 렌더링을 중단한다."""
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
             .replace('"', "&quot;"))


def pipeline_svg(out_path):
    """GitHub 은 SVG 의 <style> 를 지워버린다. 모든 색과 글꼴은 속성으로만 쓴다."""
    h = TOP + len(STAGES) * (BOX_H + GAP) + 16
    w = 760
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
         f'viewBox="0 0 {w} {h}" font-family="{FONT}">',
         f'<rect width="{w}" height="{h}" fill="#ffffff"/>']

    bands, run = [], None
    for i, (_, _, env, _) in enumerate(STAGES):
        if run and run[0] == env:
            run[2] = i
        else:
            if run:
                bands.append(run)
            run = [env, i, i]
    bands.append(run)

    label = {"input": "source", "local": "local", "gpu": "free Colab T4"}
    for env, i0, i1 in bands:
        y0 = TOP + i0 * (BOX_H + GAP) - 9
        y1 = TOP + i1 * (BOX_H + GAP) + BOX_H + 9
        fill = "#eaf3fd" if env == "gpu" else "#f4f4f4"
        p.append(f'<rect x="28" y="{y0}" width="140" height="{y1 - y0}" rx="8" '
                 f'fill="{fill}"/>')
        p.append(f'<text x="98" y="{(y0 + y1) / 2 + 4}" text-anchor="middle" '
                 f'font-size="12.5" fill="#666666">{esc(label[env])}</text>')

    for i, (name, detail, env, artefact) in enumerate(STAGES):
        y = TOP + i * (BOX_H + GAP)
        stroke = INK if env == "gpu" else "#9a9a9a"
        p.append(f'<rect x="{LEFT}" y="{y}" width="{BOX_W}" height="{BOX_H}" rx="8" '
                 f'fill="#ffffff" stroke="{stroke}" stroke-width="1.6"/>')
        p.append(f'<text x="{LEFT + 20}" y="{y + 24}" font-size="15" '
                 f'font-weight="600" fill="{TEXT}">{esc(name)}</text>')
        p.append(f'<text x="{LEFT + 20}" y="{y + 44}" font-size="12.5" '
                 f'fill="#666666">{esc(detail)}</text>')
        if artefact:
            p.append(f'<text x="{LEFT + BOX_W + 16}" y="{y + BOX_H / 2 + 4}" '
                     f'font-size="12.5" fill="{ACCENT}">&#8594; {esc(artefact)}</text>')
        if i < len(STAGES) - 1:
            x = LEFT + BOX_W / 2
            p.append(f'<line x1="{x}" y1="{y + BOX_H}" x2="{x}" y2="{y + BOX_H + GAP - 7}" '
                     f'stroke="#9a9a9a" stroke-width="1.6"/>')
            p.append(f'<path d="M{x - 5},{y + BOX_H + GAP - 11} L{x},{y + BOX_H + GAP - 2} '
                     f'L{x + 5},{y + BOX_H + GAP - 11} Z" fill="#9a9a9a"/>')

    p.append("</svg>")
    out_path.write_text("\n".join(p) + "\n")
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    print("저장:", target_figure(args.outdir / "target_prep.png"))
    print("저장:", pipeline_svg(args.outdir / "pipeline_diagram.svg"))
