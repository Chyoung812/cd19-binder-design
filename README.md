# CD19 mini-binder design — an in silico first-pass screen

A reproducible pipeline that designs small protein binders against CD19 and forwards
only the candidates that clear a pre-registered gate, so that wet-lab effort goes to a
short list rather than to everything a generative model emits.

Runs end to end on a **free Google Colab T4 (15 GB)**. No paid GPU.

> **개요** — 무료 Colab T4 환경에서 CD19 미니 바인더(60–80 aa)를 설계·선별하는 재현 가능한
> in silico 파이프라인입니다 (RFdiffusion → ProteinMPNN → AlphaFold2). 표적은 임상 CD19
> CAR-T 항체 FMC63이 붙는 에피토프(PDB 7URV)입니다.
>
> **결과** — 사전에 고정한 게이트(pLDDT ≥ 80, RMSD < 2.0 Å, ipTM ≥ 0.7)로 후보 20개 중
> 0개 통과. 같은 조건으로 한 번 더 돌려도 판정 내역(16/4/0)과 지표 중앙값이 그대로
> 재현됐습니다. 백본 20개 중 17개가 핫스팟 8 Å 이내에 닿아 있어(7URV의 실제 FMC63 계면이
> 4.3 Å), 실패 지점은 백본 생성이나 에피토프 선택이 아니라 서열 설계 단계입니다.
> 런타임 의존성이 끊긴 구간을 복구한 과정은 §6에 기록했습니다.

**TL;DR**

- **Goal** — a first-pass in silico screen for 60–80 aa non-antibody binders against the
  same CD19 epitope (C219–C222) that the clinical CAR-T antibody FMC63 engages (PDB 7URV).
- **Pipeline** — `prep_target.py` (18 Å truncation, 218 → 81 residues) → RFdiffusion →
  ProteinMPNN → AlphaFold2 with `initial_guess` → a pre-registered gate
  (pLDDT ≥ 80, RMSD < 2.0 Å, i_ptm ≥ 0.7).
- **Engineering fix** — Colab's move to Python 3.13 and the expiry of the `data.dgl.ai`
  domain both break the reference notebook; a Python 3.11 sidecar environment and a
  CUDA binary injected from the Anaconda archive restore an end-to-end run on the free T4.
- **Result** — 0 of 20 passed, and a second independent run reproduced it exactly
  (same 16 off-backbone / 4 folding split, medians within a few percent). The binders
  fold confidently (pLDDT up to 96.7) but form no interface (i_ptm 0.055–0.110).
  Measuring the backbones shows 17 of 20 contacting the hotspot, so the failure is in
  sequence design, not in backbone placement or epitope choice.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Chyoung812/cd19-binder-design/blob/main/notebooks/cd19_binder_pipeline.ipynb)

![Gate applied to the 20 candidates of the recorded run: all sit at the ipTM floor, none within 2 Å of the designed backbone](results/gate_summary.png)

What that result does and does not license you to conclude is set out in §8.

---

## 1. Why this project

Clinical CD19 CAR-T therapies use **FMC63**, a murine single-chain variable fragment.
Two properties of that choice motivate looking for an alternative:

- **Murine origin.** Host T-cell responses against FMC63-derived peptides have been
  reported in patients, and anti-CAR immunity is one proposed contributor to limited
  persistence and to failed re-dosing. The clinical evidence is observational — reviews,
  trial protocols and small selected cohorts — rather than a controlled comparison, and
  this project treats it as motivation, not as a settled result.
- **Size.** An scFv is roughly 25 kDa. A smaller binding domain changes what is possible
  in multi-specific or compact receptor designs.

This pipeline asks a narrow, answerable version of that question: **can a 60–80 aa
non-antibody binder be designed against the same CD19 epitope that FMC63 engages, and
can the designs be filtered down to a short list worth synthesising?**

It does not claim to produce a therapeutic. It produces a ranked, filtered candidate
list and an explicit account of what was ruled out and why.

---

## 2. Design controls

Generative protein design will return something for almost any input. The value is in
the constraints, so each one is stated with its reason.

### 2.1 The reference structure is the clinical one

`PDB 7URV` — CD19 extracellular domain in complex with the **FMC63 scFv**, 3.05 Å.
Chain C is CD19 (218 observed residues, 23–277, three disordered gaps); chain D is the
scFv. Using the structure of the antibody that is actually in clinical use means the
targeted surface has prior evidence of being engageable, rather than merely exposed.

### 2.2 Purification tags are stripped before design

`prep_target.py` removes C-terminal His-tags and their linkers. This matters more than
it sounds: a His-tag is a clean, accessible, highly designable surface, and left in
place the model will design a high-confidence binder against the tag instead of against
the antigen. The check is conditional — the tail is only treated as a tag when at least
three consecutive histidines are present — so a genuine C-terminal sequence is not
truncated. (The CD19 chain of 7URV carries no tag; the control is retained because the
same script is used on structures that do.)

### 2.3 Hotspots are restricted to four residues

FMC63 contacts 14 CD19 residues within 4.5 Å. Those contacts span **24.8 Å**, which no
60–80 aa binder can engage at once. Passing the whole epitope as hotspots leaves the
model unable to satisfy any part of it.

Hotspots are therefore chosen by exhaustive search over all 4-residue combinations:
among those whose own Cα spread is within 8 Å, the combination carrying the most contact
atom pairs is selected.

| | |
|---|---|
| Selected hotspots | `C219 C220 C221 C222` (Pro-Lys-Gly-Pro) |
| Cα spread | 7.9 Å |
| Contact atom pairs | 121 |
| Secondary structure | β-strand (…218) — turn (219–220) — β-strand (221…) |

**Cross-check.** Running the same procedure on `6AL5` — CD19 bound by the unrelated B43
antibody — selects the same four residues. Two independent antibodies engaging the same
face is stronger evidence for that face than either structure alone.

### 2.4 The target is truncated to fit free-tier hardware

RFdiffusion and AlphaFold memory scale with the square of total length. Full-length
target plus binder is ~300 residues, which risks OOM on a 15 GB T4 once AlphaFold runs
with `initial_guess=True`.

The target is cut to residues within 18 Å of the hotspots, and fragments shorter than
five residues are discarded so the input does not become a scatter of floating
single residues:

| | Residues | Contiguous segments |
|---|---|---|
| Full antigen | 218 | 4 |
| Truncated (18 Å) | 81 | 5 |

![Cα trace of 7URV chain C before and after the cut, in the same projection: the 137 removed residues in grey, the 81 kept in blue, the C219–C222 hotspots marked](results/target_prep.png)

This is a deliberate trade, not a free optimisation — see §5. Both panels above share one
projection and frame, so what the cut removes is the difference between them. Plotted
from the deposited Cα coordinates by `make_figures.py`.

---

## 3. Pipeline

![Pipeline: 7URV into prep_target.py locally, then RFdiffusion, ProteinMPNN, AlphaFold2 and the gate on a free Colab T4, then analyze_results.py locally](results/pipeline_diagram.svg)

Steps 2–4 run through [ColabDesign](https://github.com/sokrypton/ColabDesign), which
packages RFdiffusion, ProteinMPNN and AlphaFold behind one interface. Boltz-1 was
considered and dropped: ColabDesign's `designability_test.py` already emits `plddt`,
`i_ptm`, `i_pae` and `rmsd`, so adding a second structure predictor would have cost T4
memory and wall-clock without adding a metric the gate uses.

---

## 4. Gate

Thresholds are fixed before the run, not chosen after seeing the distribution.

| Metric | Threshold | What failing it means |
|---|---|---|
| `pLDDT` | ≥ 80 | The binder does not fold confidently on its own. |
| `RMSD` (Cα) | < 2.0 Å | It folds, but not into the backbone that was designed — the sequence does not realise the intended structure. |
| `i_ptm` | ≥ 0.7 | It folds as designed, but the interface with CD19 is not predicted confidently. |

Failures are reported by category rather than pooled, because they imply different next
actions: a folding failure says the backbone is undesignable and should be regenerated;
an interface failure says the backbone folds but does not engage the hotspots, pointing
at the hotspot choice or the binder length range.

`analyze_results.py` applies the gate locally and writes a summary plus a figure. In the
figure, verdict is carried by **position relative to the threshold lines and by marker
fill**, not by colour alone — a four-colour status encoding was tested against a
colour-vision validator and rejected (pass-green and fail-red separate by ΔE 4.0 under
deuteranopia, i.e. not distinguishable).

---

## 5. Limitations

Stated plainly, because the gate is only meaningful alongside them.

- **Nothing here is a measurement.** `i_ptm` is a model's confidence in its own
  prediction, not an affinity. Clearing the gate means "worth synthesising", not "binds".
- **AlphaFold validating an RFdiffusion design is partly self-confirming.** The two
  models share training data and structural priors; their agreement is weaker evidence
  than an independent experiment.
- **Truncation can inflate confidence.** The 18 Å cut exposes surfaces that are buried in
  intact CD19. Candidates clearing the gate should be re-predicted against the
  untruncated `cd19_fmc63.pdb` before anything is ordered.
- **One epitope, one patch.** The FMC63 epitope splits into two spatially adjacent
  patches (157–168 and 217–223). This run targets the latter only.
- **No developability screening.** Sequences were not assessed for expression,
  solubility, aggregation or immunogenicity.
- **Small n.** 10 backbones × 2 sequences is demonstration scale. Published binder
  campaigns screen orders of magnitude more before selecting anything.
- **Structural caveats of the input.** 7URV is a 3.05 Å structure with three disordered
  gaps in CD19; the hotspot region itself is fully resolved.

The honest next step is wet-lab: express the shortlist and measure binding by SPR or
flow cytometry. Until that happens, this is a screening pipeline with an untested
screen.

### Where this follows the standard method, and where it does not

The method is the field's; the scale and the infrastructure are not.

| | This project | A published campaign |
|---|---|---|
| **Model stack** | RFdiffusion → ProteinMPNN → AF2 with `initial_guess` | the same stack |
| **Target preparation** | tags stripped, hotspots read off an antibody complex | the same principle |
| **Pre-registered cutoffs** | pLDDT, RMSD, i_ptm fixed before the run | in silico filtering on AF2 interface confidence |
| **Designs generated** | 10 backbones × 2 sequences = 20 | thousands, filtered down to ~95 ordered per target |
| **Environment** | free Colab T4; dependencies fetched at runtime | pinned container images on owned or cloud GPUs |
| **Validation after the gate** | none | re-prediction against the intact target, developability filters, then SPR or yeast display |

Two of these differences matter more than the rest. **Scale** is the first: a campaign
that generates thousands of backbones and orders ~95 is sampling a space this run
touched 20 points of, so 0/20 carries far less information than 0/95 would
([Watson et al. 2023](https://www.nature.com/articles/s41586-023-06415-8)). **Dependency
pinning** is the second, and it is the one this project ran into directly — a container
image would have made §6 a non-event, because the CUDA build and the Python version
would have been baked in rather than fetched from a domain that expired.

What the free tier does not change is the logic: the cutoffs were fixed before the run,
and they were not moved afterwards.

---

## 6. Engineering notes

The published RFdiffusion Colab notebook no longer installs. Two upstream distribution
channels moved out from under it, and the fixes are part of what this repository is.

**DGL has no build for the runtime Colab now ships.** Colab moved to Python 3.13. DGL's
last release, 2.4.0, predates Python 3.13 and builds up to cp312, so `pip install dgl`
resolves to a 2019-era release whose `dgl/utils.py` opens with
`from collections import Mapping` — removed from the standard library in Python 3.10.
The failure surfaces as an `ImportError` several steps away from its cause.

**The official wheel index is gone.** `data.dgl.ai`, the host in the upstream install
line, no longer serves DGL: the domain registration lapsed and it now returns a parked
page. No path under it resolves. PyPI is not a substitute — 2.2.1 publishes Windows
wheels only, and 2.1.0's `manylinux1_x86_64` wheel is 8.5 MB, a CPU build. RFdiffusion
moves its graph onto the GPU (`dgl.graph(...).to(device)` in `util_module.py`), so a CPU
build fails at run time rather than install time.

**RFdiffusion runs in its own interpreter.** It is invoked as a subprocess anyway, so it
gets a Python 3.11 environment of its own while the notebook kernel stays on Colab's
Python and never imports DGL. The one kernel-side import that reached into RFdiffusion
(`parse_pdb`, which transitively loads DGL) is replaced by a local reader; the contig
builder consumes only its residue index.

**The CUDA build is injected from the Anaconda archive.** The surviving DGL CUDA binary
is the `dglteam` channel's `dgl-2.4.0.th24.cu124-py311` package. The notebook fetches
that tarball and unpacks it into the sidecar environment's `site-packages` — no conda,
no solver, one URL. The archive's contents were checked against the environment it lands
in: `libdgl.so` links `libcudart`/`libcublas`/`libcusparse` 12, the extension carries the
`cpython-311` tag, and the shipped tensor adapters cover the pinned torch 2.4.0.

A third channel lapsed quietly: `files.ipd.uw.edu/krypton/` returns 404, taking `ananas`
and `schedules.zip` with it. Neither is required here — `ananas` serves symmetry
detection, which this design does not use, and `schedules.zip` is an IGSO3 cache
RFdiffusion recomputes when it is absent — so that download is non-fatal by design.

Pinning a reference notebook is not enough when its dependencies are served from
domains that can expire. Anyone re-running this should expect to re-source DGL again.

---

## 7. Repository

| Path | What it is |
|---|---|
| `prep_target.py` | Fetches 7URV, extracts the FMC63 epitope, selects hotspots, strips tags, truncates, writes the target PDB and the contig/hotspot strings for the notebook. |
| `notebooks/cd19_binder_pipeline.ipynb` | Single Colab notebook: RFdiffusion → ProteinMPNN → AlphaFold → gate → `results/candidates.csv`. Includes optional Drive backup so a reclaimed session does not lose finished backbones. |
| `analyze_results.py` | Applies the gate locally, prints the summary table, writes `results/gate_summary.png`, and `results/passing_candidates.csv` if anything clears the gate. |
| `make_figures.py` | Redraws the two documentation figures from the deposited coordinates: `results/target_prep.png` and `results/pipeline_diagram.svg`. |
| `data/target/` | Prepared targets: `cd19_fmc63.pdb` (full) and `cd19_fmc63_trim.pdb` (18 Å). |
| `results/outputs/`, `results/outputs_rep2/` | The RFdiffusion backbones of the two runs, as generated. Chain A is the truncated target, chain B the binder; hotspot `C219` is renumbered to `A155` by ColabDesign's `fix_pdb`. |
| `results/backbone_hotspot_distance*.csv` | Binder-to-hotspot Cα distance measured on those backbones, written by the notebook as they are produced (§8). |
| `results/candidates_rep2.csv` | Gate results for the second run of the same conditions. A run with `use_beta_model=True` writes `*_beta.csv` instead, so the files never overwrite each other. |

### Reproducing

```bash
python3 -m venv .venv && ./.venv/bin/pip install gemmi pandas matplotlib
./.venv/bin/python prep_target.py --trim 18 --out cd19_fmc63_trim.pdb
```

Then open the notebook in Colab (Runtime → T4 GPU), upload the generated PDB, and run
top to bottom. Download `results/candidates.csv` and:

```bash
./.venv/bin/python analyze_results.py
```

---

## 8. Results

One run on a free-tier T4: 10 backbones, 2 sequences each, 20 candidates scored.
Full table in `results/candidates.csv`.

![Left: every candidate sits at the ipTM floor regardless of pLDDT. Right: RMSD to the designed backbone, none within the 2 Å band](results/gate_summary.png)

**Nothing cleared the gate.** 16 candidates failed on backbone agreement
(RMSD ≥ 2.0 Å), 4 on fold confidence (pLDDT < 80), 0 passed.

| | min | median | max |
|---|---|---|---|
| pLDDT | 76.8 | 86.0 | 96.7 |
| ipTM | 0.064 | 0.076 | 0.110 |
| interface PAE (Å) | 25.3 | 26.9 | 27.5 |
| RMSD to designed backbone (Å) | 25.5 | 53.6 | 73.6 |

### What the distribution says

This is not the spread a sampling shortfall produces. All 20 sit at the ipTM floor
within a 0.05 band, and their interface PAE is bunched into a 2.2 Å window high on a
scale that tops out near 31.75 Å, while pLDDT reaches 96.7. The binders fold
confidently and no interface is predicted for any of them. RMSD is measured after
superposing on the target, so 25–73 Å means the predicted binder
sits further from the target than its own diameter, not that it refolds into a
different shape nearby.

Sequence composition points the same way: 86% of designed residues are E, A, L, K or R,
with ~1% glycine and almost no aromatics. That is an idealised helical bundle — what the
base RFdiffusion checkpoint produces when `use_beta_model=False`, and what a binder
making no specific contacts looks like.

### What this does and does not establish

Two candidate explanations were ruled out by inspection rather than assumed. The binder
protocol was selected correctly, with the target fixed and the binder free. And the
five-segment truncated target is not silently stitched into one chain: ColabDesign
carries the residue numbering gaps through to AlphaFold's `residue_index`, so the chain
breaks are declared rather than hidden — a reasonable first suspicion given that the
largest junction spans 34.8 Å between residues the sequence places next to each other.

The remaining question was whether RFdiffusion placed the backbones against the hotspot
in the first place — the binder-to-hotspot distance in the generated backbones, before
any AlphaFold step touches them. The first run could not answer it: only
`candidates.csv` had been backed up, and the backbone PDBs were lost when the Colab
session was reclaimed.

**It has since been measured**, on two independent runs of the same conditions with the
backbones copied to Drive as they were produced:

| | run 1 | run 2 |
|---|---|---|
| sampled binder length | 75 aa | 65 aa |
| Cα distance to hotspot — min / median / max (Å) | 4.14 / 5.17 / 6.56 | 4.98 / 6.19 / 20.79 |
| backbones within 10 Å | 10 / 10 | 8 / 10 |
| backbones with no residue inside 8 Å | 0 / 10 | 3 / 10 |

**17 of the 20 backbones put a residue within 8 Å of the hotspot; 18 come within 10 Å.**
For scale, measuring the FMC63–CD19 interface in 7URV the same way gives 4.3 Å and 12
residues within 8 Å — so the backbones that do engage sit against the epitope at the
same range as the clinical antibody does. Run 2 is less consistent than run 1, and its
binders are 10 residues shorter; whether length drives that is not something these two
runs can separate.

That settles which stage failed. RFdiffusion did what it was asked: it put binders on
C219–C222. The 25–73 Å RMSD appears only after ProteinMPNN assigns a sequence and
AlphaFold re-folds it, which means the sequences do not support the backbones they were
written for. It also removes the epitope from suspicion — a surface nothing could reach
would not have produced seventeen backbones in contact with it.

### The result reproduces

Run 2 went through the full pipeline as well, and landed in the same place:

| | run 1 | run 2 |
|---|---|---|
| pLDDT — min / median / max | 76.8 / 86.0 / 96.7 | 70.9 / 85.1 / 94.8 |
| ipTM | 0.064 / 0.076 / 0.110 | 0.055 / 0.071 / 0.099 |
| interface PAE (Å) | 25.3 / 26.9 / 27.5 | 25.9 / 26.8 / 28.1 |
| RMSD (Å) | 25.5 / 53.6 / 73.6 | 31.4 / 50.0 / 70.9 |
| verdict | 16 backbone, 4 folding, **0 pass** | 16 backbone, 4 folding, **0 pass** |

Two runs that share no backbones and no sequences produce the same medians to within a
few percent and the same 16/4/0 split. This is the condition's behaviour, not one
unlucky draw — which is what makes it worth changing a condition rather than re-rolling
the same one.

One property of those backbones narrows the next condition. By Cα(i)–Cα(i+4) geometry
they are **94% helical and 2% extended** — an almost pure helical bundle, matching the
86% E/A/L/K/R sequence composition above. The notebook's own parameter note says to
switch checkpoints when the output is mostly helices, which makes `use_beta_model=True`
the one condition worth changing first.

So the honest reading is narrow but no longer open-ended: across two 20-candidate runs,
against this epitope, with these settings, nothing reached a standard worth
synthesising, and the failure sits in sequence design rather than in backbone placement
or epitope choice. A screen that rejects everything is still a screen reporting a
result, and reporting it is the point of building the gate before the designs rather
than after.

### Next steps

- **Switch the checkpoint, keep everything else.** Re-run with `use_beta_model=True`
  against the same epitope and compare ipTM and RMSD against these two. The backbones
  are 94% and 95% helical across the two runs, and that is the checkpoint's documented
  remedy.
- **Leave the epitope alone for now.** Moving to the adjacent patch (157–168) was the
  other candidate change, but the distance measurement shows C219–C222 is reachable, so
  it is no longer the first thing to vary.
- **Then raise `num_designs`.** Only once a condition produces candidates that survive
  re-folding. Two runs have already shown what this condition does; a third would not
  add to it.
