"""CD19 바인더 설계용 타겟 전처리.

기준 구조는 임상 CD19 CAR-T 가 쓰는 FMC63 scFv 와 CD19 의 복합체(PDB 7URV)다.
FMC63 이 실제로 닿는 잔기를 에피토프로 보고, 그중 접촉이 가장 조밀한 핫스팟만
RFdiffusion 에 넘긴다. 정제용 태그는 제거한다 — 남겨두면 모델이 CD19 가 아니라
태그에 붙는 바인더를 설계한다.
"""

import argparse
import itertools
import sys
import urllib.request
from pathlib import Path

import gemmi

ROOT = Path(__file__).parent
PDB_DIR = ROOT / "data" / "pdb"
OUT_DIR = ROOT / "data" / "target"

CONTACT_CUTOFF = 4.5   # 중원자 간 접촉으로 볼 거리 (A)
PATCH_CUTOFF = 8.0     # 핫스팟을 한 패치로 묶을 CA 반경 (A)
MIN_TAG_HIS = 3        # 연속 His 가 이만큼이면 정제용 태그로 본다
MIN_SEGMENT = 5        # 절단 후 남길 최소 연속 잔기 수


def fetch(pdb_id):
    PDB_DIR.mkdir(parents=True, exist_ok=True)
    path = PDB_DIR / f"{pdb_id.lower()}.cif"
    if not path.exists():
        url = f"https://files.rcsb.org/download/{pdb_id.upper()}.cif"
        print(f"내려받는 중: {url}")
        urllib.request.urlretrieve(url, path)
    return path


def load(path):
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    st.remove_ligands_and_waters()
    st.remove_hydrogens()
    return st


def one_letter(name):
    return gemmi.find_tabulated_residue(name).one_letter_code.upper()


def describe(st):
    rows = []
    for chain in st[0]:
        res = list(chain)
        if not res:
            continue
        nums = [r.seqid.num for r in res]
        gaps = [(a, b) for a, b in zip(nums, nums[1:]) if b - a > 1]
        rows.append({
            "name": chain.name,
            "n": len(res),
            "first": nums[0],
            "last": nums[-1],
            "gaps": gaps,
            "seq": gemmi.one_letter_code([r.name for r in res]),
        })
    return rows


def contacts(st, antigen, partners):
    """항원 잔기별로 파트너 체인과의 접촉 원자쌍 수를 센다."""
    ns = gemmi.NeighborSearch(st, CONTACT_CUTOFF).populate()
    hits = {}
    for res in st[0][antigen]:
        pairs = 0
        for atom in res:
            for mark in ns.find_atoms(atom.pos, "\0", radius=CONTACT_CUTOFF):
                cra = mark.to_cra(st[0])
                if cra.chain.name in partners and cra.atom.pos.dist(atom.pos) <= CONTACT_CUTOFF:
                    pairs += 1
        if pairs:
            hits[res.seqid.num] = (one_letter(res.name), pairs)
    return dict(sorted(hits.items()))


def ca_positions(st, chain, nums):
    pos = {}
    for res in st[0][chain]:
        if res.seqid.num in nums:
            atom = res.find_atom("CA", "*")
            if atom:
                pos[res.seqid.num] = atom.pos
    return pos


def spread(st, chain, nums):
    pos = ca_positions(st, chain, nums)
    return max((a.dist(b) for a in pos.values() for b in pos.values()), default=0.0)


def pick_hotspots(st, antigen, epitope, count):
    """폭이 PATCH_CUTOFF 이내인 조합 중 접촉 원자쌍 합이 가장 큰 것을 고른다.

    에피토프 전체를 주지 않는 이유: 작은 바인더 하나가 폭 25 A 에 걸친 면에
    동시에 닿을 수 없어, 넓게 주면 RFdiffusion 이 어느 쪽도 못 맞춘다.
    중심 잔기에서 반경을 재면 양쪽으로 벌어져 집합 폭이 두 배까지 커지므로,
    집합 자체의 최대 CA 거리로 제약한다.
    """
    pos = ca_positions(st, antigen, set(epitope))
    best, best_score = None, -1
    for combo in itertools.combinations(sorted(pos), count):
        width = max(pos[a].dist(pos[b]) for a in combo for b in combo)
        if width > PATCH_CUTOFF:
            continue
        score = sum(epitope[n][1] for n in combo)
        if score > best_score:
            best, best_score = combo, score
    if best is None:
        sys.exit(f"폭 {PATCH_CUTOFF} A 안에 {count}개를 모을 수 없다. --hotspots 를 줄여라.")
    return list(best), best_score


def strip_tag(chain):
    keep = list(chain)
    his_tail = 0
    for res in reversed(keep):
        if res.name == "HIS":
            his_tail += 1
        else:
            break
    if his_tail < MIN_TAG_HIS:
        return gemmi.Chain(chain.name), keep, 0
    cut = 0
    while keep and keep[-1].name in ("HIS", "GLY", "SER"):
        keep.pop()
        cut += 1
    return gemmi.Chain(chain.name), keep, cut


def segments(residues):
    """연속 구간으로 나눈다. 절단 후 contigs 를 세그먼트로 적기 위해 필요하다."""
    runs, start, prev = [], None, None
    for res in residues:
        num = res.seqid.num
        if start is None:
            start = prev = num
            continue
        if num != prev + 1:
            runs.append((start, prev))
            start = num
        prev = num
    if start is not None:
        runs.append((start, prev))
    return runs


def trim(st, antigen, keep, hotspots, radius):
    """핫스팟 주변만 남긴다. 무료 T4(15GB)에서 OOM 을 피하기 위한 절단.

    RFdiffusion·AlphaFold 메모리는 전체 길이의 제곱에 비례하므로 타겟을 줄이면
    크게 내려간다. 대신 절단면이 실제로는 단백질 내부였던 소수성 면이라
    예측 신뢰도가 과대평가될 수 있다 — 통과한 후보는 절단 없는 전체 구조로
    다시 확인해야 한다.
    """
    centers = [p for n, p in ca_positions(st, antigen, set(hotspots)).items()]
    near = []
    for res in keep:
        atom = res.find_atom("CA", "*")
        if atom and min(atom.pos.dist(c) for c in centers) <= radius:
            near.append(res)

    # 반경으로만 자르면 단일 잔기가 여럿 떠다닌다. 짧은 조각은 버린다.
    by_num = {res.seqid.num: res for res in near}
    out = []
    for start, end in segments(near):
        if end - start + 1 >= MIN_SEGMENT:
            out.extend(by_num[n] for n in range(start, end + 1) if n in by_num)
    return out


def write_antigen(st, antigen, out_name, keep):
    chain = gemmi.Chain(antigen)
    for res in keep:
        chain.add_residue(res)
    out = gemmi.Structure()
    out.add_model(gemmi.Model("1"))
    out[0].add_chain(chain)
    out.setup_entities()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / out_name
    out.write_pdb(str(path))
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pdb", default="7URV")
    ap.add_argument("--antigen", default="C", help="항원(CD19) 체인")
    ap.add_argument("--partners", nargs="+", default=["D"], help="항체(FMC63) 체인")
    ap.add_argument("--hotspots", type=int, default=4)
    ap.add_argument("--out", default="cd19_fmc63.pdb")
    ap.add_argument("--binder-len", default="60-80", help="설계할 바인더 길이 범위")
    ap.add_argument("--trim", type=float, default=0.0,
                    help="핫스팟에서 이 반경(A) 안의 잔기만 남긴다. 0 이면 절단 없음")
    args = ap.parse_args()

    st = load(fetch(args.pdb))
    print(f"{st.name}  해상도 {st.resolution} A")
    chains = {row["name"]: row for row in describe(st)}
    for row in chains.values():
        print(f"  chain {row['name']}: {row['n']} aa  {row['first']}-{row['last']}  "
              f"결측 {row['gaps'] or '없음'}")

    missing = [c for c in [args.antigen, *args.partners] if c not in chains]
    if missing:
        sys.exit(f"없는 체인: {missing}")

    epitope = contacts(st, args.antigen, set(args.partners))
    print(f"\n[에피토프] {args.antigen} 중 {'+'.join(args.partners)} 와 "
          f"{CONTACT_CUTOFF} A 이내: {len(epitope)} 잔기, 폭 {spread(st, args.antigen, set(epitope)):.1f} A")
    for num, (code, pairs) in epitope.items():
        print(f"  {code}{num:<5} 접촉 원자쌍 {pairs}")

    top, score = pick_hotspots(st, args.antigen, epitope, args.hotspots)
    print(f"\n[핫스팟] 폭 {PATCH_CUTOFF} A 이내 조합 중 접촉 합 최대 · {len(top)}개 선정")
    print(f"  폭 {spread(st, args.antigen, top):.1f} A · 접촉 합 {score}쌍 · "
          + " ".join(f"{epitope[n][0]}{n}" for n in top))

    _, keep, cut = strip_tag(st[0][args.antigen])
    print(f"\n[태그] {'제거 ' + str(cut) + ' 잔기' if cut else '정제용 태그 없음'}")

    if args.trim:
        full = len(keep)
        keep = trim(st, args.antigen, keep, top, args.trim)
        print(f"[절단] 핫스팟 {args.trim} A 이내만 유지: {full} → {len(keep)} 잔기")
        if len(keep) < args.hotspots * 3:
            sys.exit("절단이 과하다. --trim 을 늘려라.")

    path = write_antigen(st, args.antigen, args.out, keep)
    runs = segments(keep)
    print(f"\n[저장] {path}")
    print(f"  잔기 {len(keep)}개 · 구간 {len(runs)}개 · "
          + " ".join(f"{a}-{b}" for a, b in runs))

    contig = "/".join(f"{args.antigen}{a}-{b}" for a, b in runs)
    print("\n[노트북에 넣을 값]")
    print(f"  pdb      = {args.out}")
    print(f"  contigs  = {contig}:{args.binder_len}")
    print(f"  hotspot  = {','.join(f'{args.antigen}{n}' for n in top)}")
    print(f"  설계 전체 길이 ≈ {len(keep)} + {args.binder_len} 잔기")


if __name__ == "__main__":
    main()
