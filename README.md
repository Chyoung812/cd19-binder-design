# CD19 mini-binder design — an in silico first-pass screen

A reproducible pipeline that designs small protein binders against CD19 and forwards
only the candidates that clear a pre-registered gate, so that wet-lab effort goes to a
short list rather than to everything a generative model emits.

Runs end to end on a **free Google Colab T4 (15 GB)**. No paid GPU.

> **개요** — 무료 Colab T4 환경에서 CD19 미니바인더(60–80 aa)를 설계하고 선별하는 재현
> 가능한 in silico 파이프라인입니다 (RFdiffusion → ProteinMPNN → AlphaFold2). 표적은 임상
> CD19 CAR-T 항체 FMC63이 결합하는 에피토프(PDB 7URV)입니다.
>
> **결과** — 총 8회 실행해 백본 80개를 만들고 후보 서열 400개를 얻었습니다. 실행 전에 정해둔
> 게이트 기준 세 가지(pLDDT·RMSD·ipTM)를 모두 통과한 후보는 3개였지만, **셋 다 표적
> 에피토프에서 17.2 Å 떨어진 백본에서 나왔습니다.** 세 지표 모두 결합 위치를 평가하지
> 않았기 때문입니다. 핫스팟 접촉(8 Å 이내)을 네 번째 기준으로 추가했고(§10), 이 기준까지
> 적용하면 통과한 후보는 400개 중 0개입니다.
>
> **설계 성공 여부를 가른 것은 백본이 놓인 위치였습니다**(§12). 백본 80개를 에피토프와의
> 거리로 나누면, **에피토프(C219–C222)에서 8 Å 이내인 백본 54개에서는 pLDDT 80 이상이면서
> ipTM 0.2 이상인 후보가 0개, 에피토프를 벗어난 백본 26개에서는 후보 18개가 나왔습니다.**
> 8회 전체에서 예외는 없었습니다. 체크포인트 두 가지, 핫스팟 유도 포텐셜, contig 순서 변경을
> 모두 시험했지만 결과는 달라지지 않았습니다.
>
> 따라서 실패 원인은 서열 설계 단계나 체크포인트 선택이 아닙니다. **표적을 18 Å로 자른 조건과
> 60–80 aa 길이 범위에서는 FMC63 에피토프에 놓인 백본에서 기준을 만족하는 서열이 나오지
> 않았습니다.** 대신 모델은 같은 대안 부위를 반복해서 찾아냈습니다. 후보 18개를 낸 백본 6개는
> 서로 다른 두 실행에서 나왔는데도 C70–C71, C87, C109–C112를 모두 함께 접촉하고, 어느 것도
> C219–C222에는 닿지 않습니다. 런타임 의존성 복구와 교란 변수 통제 과정은 §6에 정리했습니다.

**TL;DR**

- **Goal** — a first-pass in silico screen for 60–80 aa non-antibody binders against the
  same CD19 epitope (C219–C222) that the clinical CAR-T antibody FMC63 engages (PDB 7URV).
- **Pipeline** — `prep_target.py` (18 Å truncation, 218 → 81 residues) → RFdiffusion →
  ProteinMPNN → AlphaFold2 with `initial_guess` → a pre-registered gate
  (pLDDT ≥ 80, RMSD < 2.0 Å, i_ptm ≥ 0.7).
- **Engineering fix** — Colab's move to Python 3.13 and the expiry of the `data.dgl.ai`
  domain both break the reference notebook; a Python 3.11 sidecar environment and a
  CUDA binary injected from the Anaconda archive restore an end-to-end run on the free T4.
- **Result** — eight runs, 400 candidates, 80 backbones. Three cleared the three
  confidence criteria; **all three came from one backbone sitting 17.2 Å off the specified
  epitope**, which is how the gate turned out to be measuring folding and interface
  confidence but never *location*. Epitope contact became a fourth criterion, and against
  it the count is 0 of 400 (§10).
- **What the runs separate** — not the checkpoint: the *site* (§12). Split the 80
  backbones by distance and the separation is without exception — **of the 54 that reached
  the epitope, 0 produced a candidate strong on both confidence axes; of the 26 that
  missed it, 18 did.** Two checkpoints, a guiding potential and two contig orders all fall
  on the same line.
- **What that means** — the failure is not sequence design and not the checkpoint. The
  FMC63 epitope is not a designable site under these settings, and the model keeps
  finding a different one: the six backbones behind all 18 strong candidates came from
  two different runs, yet every one of them contacts C70–C71, C87 and C109–C112, and none
  of them touches C219–C222.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Chyoung812/cd19-binder-design/blob/main/notebooks/cd19_binder_pipeline.ipynb)

![Gate applied to the 20 candidates of the recorded run: all sit at the ipTM floor, none within 2 Å of the designed backbone](results/gate_summary.png)

What that result does and does not license you to conclude is set out in §8. §9 through
§11 report what changed as conditions were varied, and why the first passing candidates
led to the gate being tightened rather than to a wet-lab shortlist. §12 is the result:
a control run that separates the one variable those sections had left confounded.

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

These three were fixed before the first run and are the gate the recorded runs were
scored under. None of them measures *where* on the target the binder sits — a gap that
only became visible once candidates started passing, and that §10 closes with a fourth
criterion.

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
- **Small n.** 400 candidates from 80 backbones across eight runs is demonstration scale.
  Published binder campaigns screen orders of magnitude more before selecting anything.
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
| **Pre-registered cutoffs** | pLDDT, RMSD, i_ptm fixed before the run; epitope contact added after §10 | in silico filtering on AF2 interface confidence |
| **Designs generated** | 400 across eight runs (80 backbones × 2 or 8 sequences) | thousands, filtered down to ~95 ordered per target |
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

### Two bugs that would have failed silently

Both of these produced a plausible-looking number rather than an error, which is the
failure mode this project exists to catch.

**A duplicated merge hid the epitope criterion.** The notebook's gate cell was changed to
attach the backbone–hotspot distance to each candidate, and `analyze_results.py` already
did the same merge on load. With the column present twice, pandas split it into
`min_ca_dist_x` and `min_ca_dist_y`, so the lookup for `min_ca_dist` found nothing and
every candidate was labelled `pass (epitope unverified)` — the one label written to mean
*we did not check*, applied to runs where the distance was sitting in the file. It was
caught by a figure footer reading `EPITOPE NOT CHECKED` while the console above it
reported the distance file as loaded. `load()` now detects a column that is already
present instead of merging again.

**The guiding-potential run changed two things at once.** RFdiffusion's binder potentials
read the binder off the front of the contig (`xyz[:binderlen]`), and `ContigMap` only
treats the *last* chunk as the receptor. With this project's `target:binder` ordering,
`binderlen` came out as the whole complex and the potential's hotspot indices ran past
the end of the array. Enabling the potential therefore required reordering the contig —
and that reorder also changes how the truncated target is represented (its four real
residue-number gaps stop being collapsed into one). Tying the two together would have
made the result uninterpretable, so the reorder is a separate switch (`binder_first`) and
the control run that isolates it is §12. The control is what produced the project's
result; the potential run on its own would have supported the opposite conclusion.

---

## 7. Repository

| Path | What it is |
|---|---|
| `prep_target.py` | Fetches 7URV, extracts the FMC63 epitope, selects hotspots, strips tags, truncates, writes the target PDB and the contig/hotspot strings for the notebook. |
| `notebooks/cd19_binder_pipeline.ipynb` | Single Colab notebook: RFdiffusion → ProteinMPNN → AlphaFold → gate → `results/candidates.csv`. Includes optional Drive backup so a reclaimed session does not lose finished backbones. |
| `analyze_results.py` | Applies the four-criterion gate locally, prints the summary table and any off-target candidates, and writes `results/gate_summary.png`. It pairs each `candidates*.csv` with the `backbone_hotspot_distance*.csv` of the same tag; with no distance file it labels verdicts `pass (epitope unverified)` rather than `pass`. |
| `make_figures.py` | Redraws the two documentation figures from the deposited coordinates: `results/target_prep.png` and `results/pipeline_diagram.svg`. |
| `data/target/` | Prepared targets: `cd19_fmc63.pdb` (full) and `cd19_fmc63_trim.pdb` (18 Å). |
| `results/outputs*/` | The RFdiffusion backbones of all eight runs, as generated — `outputs/`, `outputs_rep2/`, `outputs_rep3/`, `outputs_base_s8/` are the base checkpoint; `outputs_beta/`, `outputs_beta_s8/`, `outputs_beta_guide_s8/` and `outputs_beta_reorder_s8/` the beta one. ColabDesign's `fix_pdb` assigns chains in contig order, so the first six runs are target A / binder B and the last two — which put the binder first (§12) — are binder A / target B. Hotspot `C219` is renumbered to residue 155 of the target chain in every run. |
| `results/backbone_hotspot_distance*.csv` | Binder-to-hotspot Cα distance measured on those backbones, written by the notebook as they are produced. This is the measurement that caught the epitope drift in §10. |
| `results/candidates*.csv` | Gate results per run. The notebook tags the run condition into the filename, from the `run_label` form field or from the checkpoint and sequence count, and refuses any name already present on Drive — so no run can overwrite an earlier one's candidates, distances or backbones. `_rep2`/`_rep3` were renamed by hand, before that guard existed. |
| `results/gate_summary_*.png` | The same gate plot for the other runs — `analyze_results.py --csv results/candidates_beta_s8.csv --out results/gate_summary_beta_s8.png`. |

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

**It has since been measured**, on three independent runs of the same conditions with
the backbones copied to Drive as they were produced:

| | run 1 | run 2 | run 3 |
|---|---|---|---|
| sampled binder length | 75 aa | 65 aa | 74 aa |
| Cα distance to hotspot — min / median / max (Å) | 4.14 / 5.17 / 6.56 | 4.98 / 6.19 / 20.79 | 4.89 / 6.21 / 8.76 |
| backbones within 10 Å | 10 / 10 | 8 / 10 | 10 / 10 |
| backbones with no residue inside 8 Å | 0 / 10 | 3 / 10 | 1 / 10 |

**26 of the 30 backbones put a residue within 8 Å of the hotspot; 28 come within 10 Å.**
For scale, measuring the FMC63–CD19 interface in 7URV the same way gives 4.3 Å and 12
residues within 8 Å — so the backbones that do engage sit against the epitope at the
same range as the clinical antibody does.

That settles which stage failed. RFdiffusion did what it was asked: it put binders on
C219–C222. The 25–73 Å RMSD appears only after ProteinMPNN assigns a sequence and
AlphaFold re-folds it, which means the sequences do not support the backbones they were
written for. It also removes the epitope from suspicion — a surface nothing could reach
would not have produced twenty-six backbones in contact with it.

### The result reproduces

The base condition was run three times in all. Each run draws its own backbones and its
own sequences, and all three land in the same place:

| | run 1 | run 2 | run 3 |
|---|---|---|---|
| pLDDT — min / median / max | 76.8 / 86.0 / 96.7 | 70.9 / 85.1 / 94.8 | 69.3 / 83.4 / 94.2 |
| ipTM | 0.064 / 0.076 / 0.110 | 0.055 / 0.071 / 0.099 | 0.052 / 0.079 / 0.101 |
| interface PAE (Å) | 25.3 / 26.9 / 27.5 | 25.9 / 26.8 / 28.1 | 25.6 / 26.8 / 28.1 |
| RMSD (Å) | 25.5 / 53.6 / 73.6 | 31.4 / 50.0 / 70.9 | 25.8 / 45.6 / 69.5 |
| verdict | 16 / 4 / **0 pass** | 16 / 4 / **0 pass** | 12 / 8 / **0 pass** |

Across 60 candidates sharing no backbones and no sequences, **not one reached ipTM 0.11.**
This is the condition's behaviour, not an unlucky draw — which is what makes it worth
changing a condition rather than re-rolling the same one.

One property of those backbones picked the condition to change. By Cα(i)–Cα(i+4)
geometry they are **94–95% helical and 1–2% extended** in all three runs — an almost
pure helical bundle, matching the 86% E/A/L/K/R sequence composition above. The
notebook's own parameter note says to switch checkpoints when the output is mostly
helices.

## 9. Changing one condition: the beta checkpoint

`use_beta_model=True`, everything else held fixed — same epitope, same contigs, same
hotspots, same gate, same 10 × 2 sampling.

**The checkpoint does what it claims.** Secondary structure moves decisively:

| | base (3 runs, 30 backbones) | beta (10 backbones) |
|---|---|---|
| helical | 93.5–94.8% | **59.1%** |
| extended | 0.7–1.5% | **24.3%** |
| sequence composition | 86% E/A/L/K/R | 20.6% A, 14.0% E, 12.5% L, 7.8% V, 6.6% P |

And the interface metrics move with it:

| | base (60 candidates) | beta (20 candidates) |
|---|---|---|
| ipTM — min / median / max | 0.052 / 0.076 / 0.110 | 0.070 / 0.104 / **0.656** |
| candidates above ipTM 0.2 | **0 of 60** | **4 of 20** |
| best interface PAE (Å) | 25.3 | **12.3** |
| RMSD — median | ~50 | **20.2** |

![The beta run: candidates with high ipTM sit low on pLDDT and vice versa, and none reaches the pass region](results/gate_summary_beta.png)

### Still 0 of 20 — but failing differently

Nothing passed here either, and the reason is specific. **pLDDT and ipTM are negatively
ranked (Spearman −0.60).** The two groups do not overlap:

| | pLDDT | ipTM |
|---|---|---|
| the 4 candidates with ipTM ≥ 0.28 | 54.1, 54.6, 61.3, 73.5 | 0.286–0.656 |
| the 6 candidates with pLDDT ≥ 80 | 80.1–94.9 | 0.070–0.099 |

So the base condition's single failure mode has split into two. Base designs folded
confidently and formed no interface at all. Beta designs either fold or form an
interface, and no single design does both.

### One caveat that matters

The beta backbones **left the hotspot.** Only 1 of 10 has a residue within 8 Å of
C219–C222 (base: 7–10 of 10), and the two best-scoring designs sit 17.4 Å away. Across
the beta run, hotspot contact and ipTM are *negatively* ranked (Spearman −0.41).

That means the improved interface confidence is not evidence of progress toward the
stated target. AlphaFold is reporting a plausible interface *somewhere* on the truncated
CD19 surface, not at the epitope the design was specified against. An ipTM of 0.656 at
the wrong site does not advance a CD19 CAR-T replacement; it only shows the metric can
move when the backbone distribution changes.

### Where this leaves it

Four runs, 80 candidates, 0 passes — and the gate was never adjusted to produce one.

What the comparison established:

- The base checkpoint's helical bias is real, reproducible across three runs, and the
  beta checkpoint fixes it (94% → 59% helical).
- Interface confidence responds to that change, by roughly a factor of six at the top
  of the distribution.
- But the two requirements — folding confidently and forming an interface — now trade
  off against each other, and the beta backbones drift off the specified epitope.

A screen that rejects everything is still a screen reporting a result, and reporting it
is the point of building the gate before the designs rather than after.

### Next steps

*(The first of these was run; §10 reports it.)*

- **Recover folding confidence on the beta backbones.** They are the only ones that
  produced interfaces. More sequences per backbone (`num_seqs` above 2) or
  `use_solubleMPNN=True` are the cheap variables; neither has been tried.
- **Constrain the drift.** The beta backbones moved 15–20 Å off C219–C222 while the
  base ones stayed within 8 Å. Whether stronger hotspot weighting holds them there, at
  this backbone diversity, is untested.
- **Only then raise `num_designs`.** Sampling more of a condition is worth it once a
  condition produces candidates that clear two criteria at once. None has yet.

---

## 10. The first passes — and what they exposed about the gate

The first item in §9's next steps was to give the beta backbones more sequences each.
That run was done: `use_beta_model=True`, `num_seqs=8`, 10 backbones, 80 candidates.

**It worked as predicted, and it produced the project's first passes.**

| | beta, 2 seqs (20 candidates) | beta, 8 seqs (80 candidates) |
|---|---|---|
| pLDDT ≥ 80 | 6 | **35** |
| ipTM — median / max | 0.104 / 0.656 | 0.166 / **0.757** |
| best interface PAE (Å) | 12.3 | **7.40** |
| RMSD < 2.0 Å | 0 | **4** |
| pLDDT ≥ 80 **and** ipTM ≥ 0.2 | **0** | **14** |
| pLDDT–ipTM rank correlation | **−0.60** | **−0.06** |
| **cleared the gate** | 0 | **3** |

![The 8-sequence beta run: three candidates clear both confidence thresholds but are marked off-target](results/gate_summary_beta_s8.png)

The three crosses sit inside the cleared band on confidence alone. The next section is
about where they actually are.

The trade-off §9 described is gone. At two sequences per backbone, folding confidently
and forming an interface were mutually exclusive (Spearman −0.60); at eight they are
simply uncorrelated (−0.06), and 14 candidates do both. For *these* backbones, sampling
depth was the binding constraint on sequence design — §11 runs the same test on the base
backbones, where it is not.

Three candidates cleared all three pre-registered thresholds:

| design | seq | pLDDT | ipTM | i_pae (Å) | RMSD (Å) |
|---|---|---|---|---|---|
| 0 | 6 | 88.76 | 0.753 | 7.78 | 1.76 |
| 0 | 2 | 86.34 | 0.745 | 7.40 | 1.20 |
| 0 | 0 | 81.33 | 0.709 | 8.38 | 1.45 |

### The passes are at the wrong site

All three come from the same backbone, `design 0`. That backbone's closest Cα to
C219–C222 is **17.21 Å**, with **zero** residues within 8 Å. And it is not an outlier —
in this run *all ten* beta backbones missed the epitope:

| | base (30 backbones) | beta, 2 seqs | beta, 8 seqs |
|---|---|---|---|
| backbones with a residue within 8 Å of C219–C222 | 26 of 30 | 1 of 10 | **0 of 10** |
| closest Cα distance, median (range) | 5.9 Å (4.1–20.8) | 16.5 Å (5.4–19.8) | **17.5 Å (15.6–19.6)** |

So the gate certified three binders against a site the project never specified. Adding
epitope contact as a fourth criterion removes all of them:

| Criteria | Passing |
|---|---|
| pLDDT ≥ 80, RMSD < 2.0 Å, i_ptm ≥ 0.7 | 3 of 80 |
| + at least one binder residue within 8 Å of C219–C222 | **0 of 80** |
| + within 10 Å | **0 of 80** |

### Why the gate missed it

Each of the three metrics is measuring something real, and none of them is measuring
location:

- **pLDDT** scores how confidently the binder folds. It says nothing about the target.
- **RMSD** compares the AlphaFold model to the backbone RFdiffusion generated — it asks
  whether the sequence realises the designed shape, not whether that shape sits where it
  was asked to. A backbone that drifted off the hotspot and folded faithfully scores 1.2 Å.
- **i_ptm** scores confidence in *an* interface. The truncated target is 81 residues of
  continuous protein surface; a confident interface somewhere on it is not an interface
  at C219–C222.

The hotspot specification entered the pipeline at the RFdiffusion stage, as a soft
guide, and was never checked again downstream. Three metrics chosen before the run, each
individually correct, left the one thing that defines the project — *which epitope* —
unmeasured.

This surfaced only because the backbone-to-hotspot distance was being measured
separately, as a diagnostic for why the base runs were failing (§8). Had that
measurement not already existed, the honest reading of `candidates_beta_s8.csv` would
have been "3 of 80 cleared the gate, ready for wet-lab triage."

### The revised gate

Epitope contact is now a fourth criterion, applied to every future run:

| Metric | Threshold |
|---|---|
| `pLDDT` | ≥ 80 |
| `RMSD` (Cα) | < 2.0 Å |
| `i_ptm` | ≥ 0.7 |
| **min. binder–hotspot Cα distance** | **≤ 8 Å** |

`analyze_results.py` and the notebook's gate cell both apply all four, and a candidate
that clears the first three but misses the epitope is reported as `fail: off-target`
rather than pooled with the folding failures. When no distance file is present the
verdict reads `pass (epitope unverified)`, so a run that never measured the epitope
cannot produce a bare `pass`.

Every recorded run is reported against the gate it was run under, not rescored against
this one. The threshold was raised, never lowered, and the counts
above state both figures.

### Where this leaves it

At this point: five runs, 160 candidates. Three cleared the original gate; none clears
the revised one.

- Sampling depth was the limit on sequence design *for the beta backbones*, and eight
  sequences per backbone resolved it — pLDDT ≥ 80 went from 6 of 20 to 35 of 80, and the
  folding/interface trade-off disappeared. §11 shows this does not generalise.
- The beta checkpoint buys backbone diversity at the cost of hotspot adherence: 26 of 30
  base backbones reached the epitope, 0 of 10 beta ones did.
- The two conditions that work are therefore in tension, and nothing in this project has
  yet produced a backbone that is both non-helical and on-target.

### Next steps

- **Hotspot weighting on the beta checkpoint.** This is now the single blocking question:
  the beta backbones are the designable ones, and all of them miss. RFdiffusion's
  hotspot guidance is soft; whether raising it holds the backbones at C219–C222 without
  collapsing the diversity gain is untested.
- **Eight sequences on the base backbones.** The base runs were sampled at two sequences
  per backbone. The base backbones *are* on-target; they have never been sampled deeply
  enough to say whether their sequences are designable. *(Run; §11.)*
- **Filter during the run, not after.** The distance measurement runs on the backbones
  before sequence design starts. A backbone 17 Å off the epitope can be discarded there,
  before eight sequences and eight AlphaFold predictions are spent on it.

---

## 11. The two requirements separate cleanly by checkpoint

The second item above was run: the base checkpoint, `num_seqs=8`, everything else fixed.
10 backbones, 80 candidates. Secondary structure came back 92.9% helical, confirming the
base checkpoint was the one applied.

**These are the best-targeted backbones of the project.** All 10 put a residue within
8 Å of C219–C222, at a median closest approach of 5.94 Å (range 4.30–7.45) — tighter
than any previous run, and in the same band as FMC63 itself (4.3 Å).

**Nothing cleared the gate, and nothing came close.**

| | base, 2 seqs (run 1) | base, 8 seqs |
|---|---|---|
| pLDDT ≥ 80 | 16 of 20 (80%) | 52 of 80 (65%) |
| ipTM — max | 0.110 | **0.181** |
| RMSD — min (Å) | 25.5 | **11.07** |
| pLDDT ≥ 80 **and** ipTM ≥ 0.2 | 0 | **0** |
| cleared the gate | 0 | **0** |

Quadrupling the sequences moved the best ipTM from 0.110 to 0.181 and the best RMSD from
25.5 Å to 11.1 Å. Both are still far outside the thresholds — ipTM needs 0.7 and RMSD
needs 2.0 Å. There is no trade-off left to resolve here either (rank correlation +0.24),
because no candidate is good on both axes to begin with.

### What the same change did to each checkpoint

| 2 → 8 sequences per backbone | base | beta |
|---|---|---|
| pLDDT ≥ 80 | 80% → 65% | 30% → **44%** |
| ipTM — max | 0.110 → 0.181 | 0.656 → **0.757** |
| RMSD — min (Å) | 25.5 → 11.1 | 5.7 → **1.20** |
| pLDDT ≥ 80 and ipTM ≥ 0.2 | 0 → **0** | 0 → **14** |

The same intervention that unlocked the beta backbones does nothing for the base ones.
Sequence sampling depth was never the project's limitation; it was the beta backbones'
limitation.

### The result, stated as a 2×2

Six runs, 240 candidates, 60 backbones. Grouped by checkpoint, the two requirements
separated without overlap:

| | reached the epitope (≤ 8 Å) | cleared the three confidence criteria |
|---|---|---|
| **base** (4 runs, 140 candidates) | **36 of 40 backbones** | **0 of 140** |
| **beta** (2 runs, 100 candidates) | **1 of 20 backbones** | **3 of 100** |

Read at the time, this said the checkpoint decides which of the two requirements a run
can satisfy. That reading was wrong, and §12 replaces it: the checkpoint only decides
*where the backbone sits*, and it is the site that decides designability. The split
itself survives — it is the attribution that does not.

### What this established

That with this target, this truncation, this binder length range and these two
checkpoints, the two requirements had not been met together in 240 candidates. It did not
establish that they could not be, and the parameter that most directly addressed the
split — hotspot weighting — had not been varied. §12 varies it.

---

## 12. It is not the checkpoint. It is the site.

Two runs close §11's open question. Both use the beta checkpoint, `num_seqs=8`, and
everything else as recorded; they differ from each other in one switch.

| | **run 7** `beta_guide_s8` | **run 8** `beta_reorder_s8` |
|---|---|---|
| hotspot guiding potential | `binder_distance_ReLU` | **none** |
| contig order | binder first | binder first |

Run 7 was the intended experiment. Run 8 is its control, and it is the one that produced
the answer.

### The potential was not what moved the binder

Enabling a binder potential requires putting the binder first in the contig (§6). Run 8
makes that reorder alone, with no potential, and the backbones still arrive:

| | beta, 8 seqs (§11) | + potential | **+ reorder only** |
|---|---|---|---|
| backbones within 8 Å | 0 of 10 | 8 of 10 | **9 of 10** |
| closest approach, median | 17.5 Å | 5.2 Å | **5.3 Å** |
| ipTM — max | 0.757 | 0.547 | **0.806** |
| i_pae — min | 7.40 | 18.02 | **8.90** |
| RMSD — min (Å) | 1.20 | 11.20 | **2.80** |

The contig order is what put the binder on the epitope. The potential was not needed for
it, and every confidence metric is worse with it than without — `binder_distance_ReLU`
pulls *every* binder residue toward the hotspot, and RFdiffusion's own documentation
warns that its potentials "interact weirdly with hotspot residues in PPI". The 8-of-10
versus 9-of-10 difference is one backbone in ten and is not evidence either way.

### Within run 8, only the backbone that missed is designable

Run 8's ten backbones, grouped by where they landed:

| | ipTM — max | i_pae — min | RMSD — min (Å) |
|---|---|---|---|
| **9 backbones on the epitope** (4.6–7.1 Å) | 0.562 | 14.29 | **32.71** |
| **1 backbone that missed** (17.3 Å) | **0.806** | **8.90** | **2.80** |

All four candidates strong on both confidence axes came from that single off-target
backbone. Its ipTM of 0.806 is the highest in the project. It fails the gate only on
RMSD, at 2.80 Å against a 2.0 Å threshold.

![Run 8: four candidates sit inside the pLDDT and ipTM pass region but are hollow, having failed on RMSD, and every one of them comes from the single backbone 17.3 Å off the epitope](results/gate_summary_beta_reorder_s8.png)

### Across all eight runs the separation has no exceptions

| condition | within 8 Å | ipTM max | RMSD min (Å) | strong candidates |
|---|---|---|---|---|
| base ×4 | 36 of 40 | 0.181 | 11.07 | **0** |
| beta, 2 seqs | 1 of 10 | 0.656 | 5.72 | **0** |
| beta, 8 seqs | 0 of 10 | 0.757 | 1.20 | 14 |
| beta + potential | 8 of 10 | 0.547 | 11.20 | **0** |
| beta + reorder | 9 of 10 | 0.806 | 2.80 | 4 |

*"Strong" means pLDDT ≥ 80 and ipTM ≥ 0.2 — a floor an order of magnitude below the
gate, chosen so the comparison is not decided by the threshold.*

> **Of the 54 backbones that reached the epitope, 0 produced a strong candidate.
> Of the 26 that missed it, 18 did.**

Eight runs, two checkpoints, a guiding potential and two contig orders fall on the same
line. The 2×2 of §11 was real but misattributed: the checkpoint sets where a backbone
lands, and where it lands sets whether it can be designed.

### The model keeps finding the same other site

Six backbones produced the 18 strong candidates: designs 0, 4, 7, 8 and 9 of run 6, and
design 3 of run 8 — two different contig orders in two different runs. Over the 10 Å Cα
contact set, **all six contact C70–C71, C87 and C109–C112, and none of them touches
C219–C222.** They are not one identical interface — pairwise overlap ranges from Jaccard
0.28 to 0.78 — but they sit on the same face. Across the two runs, run 6's design 0
(17.21 Å) and run 8's design 3 (17.27 Å) share **24 residues** (Jaccard 0.57): C70–C71,
C87–C95 and C109–C125.

### What this does and does not establish

It establishes that under this truncation, this hotspot definition and this 60–80 aa
window, backbones placed on the FMC63 epitope have not yielded a designable sequence in
400 candidates, while backbones on one other face of CD19 have yielded every strong
candidate the project has produced.

It does not establish that the alternative patch is a usable binding site. Nothing here
is a binding measurement, the patch was found by the model rather than chosen, and a
binder there would not be a CD19 CAR-T replacement — the point of targeting C219–C222 was
to engage the epitope FMC63 engages. It also does not establish *why* the epitope is
hard; the truncation that made the target fit a free T4 (§2.4) removes surface that a
binder might otherwise use, and that is not separable from the epitope itself here.

### Next steps

- **A wider truncation around C219–C222.** The most likely confound in the result above
  and the one that has never been varied. If the epitope becomes designable at 24 Å, the
  finding is about the truncation; if not, it is about the site.
- **Binder length.** Fixed at 60–80 aa for all eight runs. The epitope-adjacent surface
  left after truncation is small, and a shorter binder may be the better test of it.
- **Filter during the run, not after** — unchanged from §10. 80 backbones have now been
  measured, and the measurement costs nothing next to the sequence design that follows
  it. On this evidence it would have saved roughly two thirds of the AlphaFold time.
