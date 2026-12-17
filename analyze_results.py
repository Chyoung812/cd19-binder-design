"""Colab 에서 받은 candidates.csv 를 읽어 게이트 통과 후보를 추리고 그림을 그린다.

게이트는 노트북과 같은 값을 쓴다. 통과 = 합성해 볼 가치가 있다는 뜻이지
결합한다는 뜻이 아니다.

지표 셋에 더해 바인더가 지정한 핫스팟에 닿았는지까지 본다. 거리 CSV 가 있으면
같은 폴더에서 이름 규칙으로 찾아 쓰고, 없으면 통과 표기에 그 사실을 남긴다.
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
# 네 번째 기준. 앞의 셋은 바인더가 접히는지와 계면이 잡히는지만 보고 그게 어느
# 자리인지는 보지 않는다. 이 기준이 없을 때 지정한 에피토프에서 17 A 떨어진
# 후보 3개가 통과로 보고됐다 (README §10).
HOTSPOT_MAX = 8.0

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
    dist = getattr(row, "min_ca_dist", None)
    if dist is None or pd.isna(dist):
        # 거리를 모르는 채로 "pass" 를 쓰지 않는다. 그 표기가 그대로 통과 목록에
        # 실리면 에피토프를 확인했다는 뜻으로 읽힌다.
        return "pass (epitope unverified)"
    if dist > HOTSPOT_MAX:
        return "fail: off-target"
    return "pass"


def distance_path_for(csv_path):
    name = csv_path.name.replace("candidates", "backbone_hotspot_distance", 1)
    return csv_path.parent / name


def load(path, dist_path=None):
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

    if dist_path is None:
        dist_path = distance_path_for(path)
    if "min_ca_dist" in df.columns:
        # 노트북 게이트 셀이 이미 붙여 보낸 경우다. 한 번 더 merge 하면 _x/_y 로 갈려
        # 거리를 아는 채로 "epitope unverified" 가 찍힌다.
        print("핫스팟 거리: CSV 에 이미 들어 있다")
    elif dist_path.exists() and "design" in df.columns:
        dist = pd.read_csv(dist_path)[["design", "min_ca_dist"]]
        df = df.merge(dist, on="design", how="left")
        print(f"핫스팟 거리: {dist_path.name}")
    else:
        print(f"핫스팟 거리 없음 ({dist_path.name}) — 에피토프 기준을 적용하지 못한다")

    df["verdict"] = df.apply(verdict, axis=1)
    return df


def summarise(df):
    print(f"후보 {len(df)}개\n")
    counts = df["verdict"].value_counts()
    for name in ("pass", "pass (epitope unverified)", "fail: off-target",
                 "fail: interface", "fail: folding",
                 "fail: not the designed backbone"):
        if name in counts:
            print(f"  {name:34} {counts[name]:>3}")
    print()

    cols = [c for c in ("design", "n", "plddt", "iptm", "rmsd", "ipae",
                        "min_ca_dist", "length") if c in df.columns]
    print("지표 요약")
    print(df[[c for c in cols if c not in ("design", "n")]]
          .describe().loc[["min", "50%", "max"]].round(2).to_string())

    gate = (f"pLDDT>={PLDDT_MIN:.0f}, ipTM>={IPTM_MIN}, RMSD<{RMSD_MAX}, "
            f"핫스팟<={HOTSPOT_MAX} A")
    passed = df[df.verdict.str.startswith("pass")].sort_values("iptm", ascending=False)
    print(f"\n게이트 통과 ({gate}): {len(passed)}개")
    if len(passed):
        print(passed[cols + ["verdict"]].round(3).to_string(index=False))
    else:
        print("  없음. 통과 0건도 보고할 결과다 — README 의 해석 항목을 보라.")

    off = (df.verdict == "fail: off-target").sum()
    if off:
        print(f"\n앞의 세 기준은 넘었는데 에피토프를 벗어난 후보: {off}개")
        print(df[df.verdict == "fail: off-target"][cols].round(3).to_string(index=False))
    return passed


def plot(df, out_path, simulated=False):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), width_ratios=[1.35, 1])
    fig.patch.set_facecolor("white")

    is_pass = df.verdict.str.startswith("pass")
    is_off = df.verdict == "fail: off-target"
    rest = ~is_pass & ~is_off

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

    ax1.scatter(df.loc[rest, "iptm"], df.loc[rest, "plddt"],
                s=70, facecolors="none", edgecolors=INK, lw=1.6,
                marker="o", zorder=3,
                label=f"failed a confidence criterion ({rest.sum()})")
    if is_off.any():
        ax1.scatter(df.loc[is_off, "iptm"], df.loc[is_off, "plddt"],
                    s=110, color=INK, lw=2.4, marker="x", zorder=4,
                    label=f"confident, but off-target ({is_off.sum()})")
    ax1.scatter(df.loc[is_pass, "iptm"], df.loc[is_pass, "plddt"],
                s=85, color=INK, edgecolors="white", lw=1.6,
                marker="o", zorder=5, label=f"passed all four ({is_pass.sum()})")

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
    if "min_ca_dist" not in df.columns:
        note = "EPITOPE NOT CHECKED - no distance file. " + note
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
    ap.add_argument("--distance", type=Path, default=None,
                    help="핫스팟 거리 CSV. 기본값은 --csv 와 같은 이름 규칙으로 찾는다")
    ap.add_argument("--simulated", action="store_true",
                    help="입력이 더미임을 그림에 표시한다")
    args = ap.parse_args()

    if not args.csv.exists():
        sys.exit(f"없는 파일: {args.csv}\n먼저 노트북을 돌려 candidates.csv 를 받아라.")

    df = load(args.csv, args.distance)
    passed = summarise(df)
    plot(df, args.out, simulated=args.simulated)

    if len(passed):
        top = args.out.parent / "passing_candidates.csv"
        passed.to_csv(top, index=False)
        print(f"통과 후보 저장: {top}")


if __name__ == "__main__":
    main()
