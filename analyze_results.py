"""Colab 에서 받은 candidates.csv 를 읽어 게이트 통과 후보를 추리고 그림을 그린다.

게이트는 노트북과 같은 값을 쓴다. 통과 = 합성해 볼 가치가 있다는 뜻이지
결합한다는 뜻이 아니다.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).parent
DEFAULT_CSV = ROOT / "results" / "candidates.csv"

PLDDT_MIN = 80.0
IPTM_MIN = 0.7
RMSD_MAX = 2.0

# 판정은 색이 아니라 마커 모양과 게이트 선이 나눈 위치로 읽는다.
# 상태색 4종을 쓰면 적록색맹에서 good 과 critical 이 구분되지 않는다.
INK = "#257de0"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e5e5e5"
PASS_BAND = "#eaf3fd"


def verdict(row):
    if row.plddt < PLDDT_MIN:
        return "fail: folding"
    if row.rmsd >= RMSD_MAX:
        return "fail: not the designed backbone"
    if row.iptm < IPTM_MIN:
        return "fail: interface"
    return "pass"


def load(path):
    df = pd.read_csv(path)
    df = df.rename(columns={"i_ptm": "iptm", "i_pae": "ipae"})
    need = {"plddt", "iptm", "rmsd"}
    missing = need - set(df.columns)
    if missing:
        sys.exit(f"필요한 지표 없음: {sorted(missing)} (있는 것: {list(df.columns)})")
    if df["plddt"].max() <= 1.0:
        df["plddt"] = df["plddt"] * 100
    if "seq" in df.columns:
        df["length"] = df["seq"].str.len()
    df["verdict"] = df.apply(verdict, axis=1)
    return df


def summarise(df):
    print(f"후보 {len(df)}개\n")
    counts = df["verdict"].value_counts()
    for name in ("pass", "fail: interface", "fail: folding",
                 "fail: not the designed backbone"):
        if name in counts:
            print(f"  {name:34} {counts[name]:>3}")
    print()

    cols = [c for c in ("design", "n", "plddt", "iptm", "rmsd", "ipae", "length")
            if c in df.columns]
    print("지표 요약")
    print(df[[c for c in cols if c not in ("design", "n")]]
          .describe().loc[["min", "50%", "max"]].round(2).to_string())

    passed = df[df.verdict == "pass"].sort_values("iptm", ascending=False)
    print(f"\n게이트 통과 (pLDDT>={PLDDT_MIN:.0f}, ipTM>={IPTM_MIN}, RMSD<{RMSD_MAX}): "
          f"{len(passed)}개")
    if len(passed):
        print(passed[cols].round(3).to_string(index=False))
    else:
        print("  없음. 통과 0건도 보고할 결과다 — README 의 해석 항목을 보라.")
    return passed


def plot(df, out_path, simulated=False):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), width_ratios=[1.35, 1])
    fig.patch.set_facecolor("white")

    is_pass = df.verdict == "pass"

    # --- 왼쪽: ipTM x pLDDT, 게이트가 나눈 영역 -----------------------------
    # 통과 영역은 두 기준을 모두 넘긴 우상단 사분면 하나뿐이다.
    xlo = min(0.35, df.iptm.min() - 0.03)
    ylo = min(55, df.plddt.min() - 3)
    ax1.set_xlim(xlo, 1.0)
    ax1.set_ylim(ylo, 100)
    ax1.add_patch(plt.Rectangle((IPTM_MIN, PLDDT_MIN), 1.0 - IPTM_MIN,
                                100 - PLDDT_MIN, color=PASS_BAND, zorder=0))
    ax1.axhline(PLDDT_MIN, color=MUTED, lw=1, ls="--", zorder=1)
    ax1.axvline(IPTM_MIN, color=MUTED, lw=1, ls="--", zorder=1)
    ax1.text(1.0 - 0.01, 100 - 0.8, "both thresholds cleared", ha="right", va="top",
             color=MUTED, fontsize=9)

    ax1.scatter(df.loc[~is_pass, "iptm"], df.loc[~is_pass, "plddt"],
                s=70, facecolors="none", edgecolors=INK, lw=1.6,
                marker="o", zorder=3, label=f"failed >=1 criterion ({(~is_pass).sum()})")
    ax1.scatter(df.loc[is_pass, "iptm"], df.loc[is_pass, "plddt"],
                s=85, color=INK, edgecolors="white", lw=1.6,
                marker="o", zorder=4, label=f"passed all three ({is_pass.sum()})")

    ax1.set_xlabel("ipTM  (interface confidence)", color=TEXT)
    ax1.set_ylabel("pLDDT  (fold confidence)", color=TEXT)
    ax1.set_title("Confidence gate  (RMSD judged separately, right)",
                  color=TEXT, loc="left", pad=10)
    # 두 라벨 모두 선 안쪽(좌·하단)에 두면 후보가 몰리는 영역과 겹친다.
    ax1.annotate(f"ipTM {IPTM_MIN}", (IPTM_MIN, 100), ha="right",
                 xytext=(-4, -12), textcoords="offset points", color=MUTED, fontsize=9)
    ax1.annotate(f"pLDDT {PLDDT_MIN:.0f}", (1.0, PLDDT_MIN), ha="right",
                 xytext=(-4, -13), textcoords="offset points", color=MUTED, fontsize=9)
    ax1.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=TEXT)

    # --- 오른쪽: RMSD, 설계 백본과 얼마나 어긋났나 --------------------------
    order = df.sort_values("rmsd").reset_index(drop=True)
    y = range(len(order))
    ok = order.rmsd < RMSD_MAX
    ax2.set_xlim(0, max(RMSD_MAX * 1.3, order.rmsd.max() * 1.08))
    ax2.set_ylim(-0.8, len(order) - 0.2)
    ax2.axvspan(0, RMSD_MAX, color=PASS_BAND, zorder=0)
    ax2.axvline(RMSD_MAX, color=MUTED, lw=1, ls="--", zorder=1)
    ax2.scatter(order.rmsd, list(y), s=55, color=INK,
                edgecolors="white", lw=1.2, zorder=3)
    ax2.set_xlabel("C-alpha RMSD to designed backbone (A)", color=TEXT)
    ax2.set_ylabel("candidates, sorted by RMSD", color=TEXT)
    ax2.set_title(f"Refolds as designed: {ok.sum()} of {len(order)} within {RMSD_MAX} A",
                  color=TEXT, loc="left", pad=10)
    ax2.set_yticks([])
    ax2.annotate(f"{RMSD_MAX} A", (RMSD_MAX, -0.6), xytext=(4, 0),
                 textcoords="offset points", color=MUTED, fontsize=9)

    for ax in (ax1, ax2):
        ax.set_facecolor("white")
        ax.grid(True, color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=9)

    note = "in silico confidence only - not a binding measurement"
    if simulated:
        note = "SIMULATED DATA - layout check only. " + note
    fig.text(0.01, 0.015, note, color=MUTED, fontsize=8.5)

    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    print(f"\n그림 저장: {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "gate_summary.png")
    ap.add_argument("--simulated", action="store_true",
                    help="입력이 더미임을 그림에 표시한다")
    args = ap.parse_args()

    if not args.csv.exists():
        sys.exit(f"없는 파일: {args.csv}\n먼저 노트북을 돌려 candidates.csv 를 받아라.")

    df = load(args.csv)
    passed = summarise(df)
    plot(df, args.out, simulated=args.simulated)

    if len(passed):
        top = args.out.parent / "passing_candidates.csv"
        passed.to_csv(top, index=False)
        print(f"통과 후보 저장: {top}")


if __name__ == "__main__":
    main()
