# ResearchStudio Integration Plan

Date: 2026-07-20  
Status: DRAFT / READ-ONLY IDEATION PLAN  
Scope: research planning artifact, not paper prose  
Target direction: Q1-oriented method-direction discovery for WSI MIL reliability and selective prediction

## 1. Purpose

Use Microsoft ResearchStudio as a controlled ideation and prior-art scouting layer to help rebuild a stronger, reviewer-defensible method direction for this project.

ResearchStudio should not replace the Research OS. In this project, ResearchStudio is only allowed to propose and stress-test candidate research directions. Research OS remains responsible for hypothesis approval, target-result contracts, experiment logging, evidence tracking, and paper-writing gates.

## 2. Current project context

Current Research OS state:

- GRACE learned routing is stopped as a positive Q1 method path.
- Clean GRACE-Reg/no-routing is stopped as a positive Q1 method path.
- Uniform identity-control is diagnostic-only and does not support broad method expansion.
- The live direction is protocol-aware reliability and selective-prediction analysis for WSI MIL.

Current allowed interpretation:

- Existing artifacts suggest reliability/selective-prediction behavior is protocol- and dataset-dependent.
- Pre-GRACE Ours-GMMamba/HIER evidence is strongest on TCGA-ESCA.
- TCGA-Lung is mixed/stress-test evidence.
- GRACE diagnostics show that calibration-looking or threshold-metric gains can coexist with ranking, AUPRC, or NLL failures.

Forbidden before later gates:

- Do not claim GRACE improves WSI MIL.
- Do not claim Ours-GMMamba is SOTA across datasets.
- Do not claim universal calibration improvement.
- Do not claim novelty before prior-art check.
- Do not claim broad method superiority from one protocol family or one fold.

## 3. Integration principle

ResearchStudio output is treated as candidate research planning material only.

```text
ResearchStudio-Idea
  -> paper/literature search
  -> candidate idea cards
  -> prior-art overlap checks
  -> method-direction shortlist

Research OS
  -> hypothesis registry
  -> dialectical validation
  -> venue target
  -> target result contract
  -> experiment plan
  -> results.tsv
  -> evidence_ledger.md
  -> claim-evidence-table.md
  -> result adequacy gate
```

Any ResearchStudio-generated claim must be rewritten as one of:

- hypothesis;
- TODO_EVIDENCE_NEEDED;
- TODO_RESULT_NEEDED;
- TODO_NOVELTY_CHECK_NEEDED;
- rejected due to prior-art or feasibility risk.

## 4. Allowed ResearchStudio modules

### 4.1 ResearchStudio-Idea

Allowed and recommended.

Use for:

- literature-driven gap scouting;
- candidate method/direction generation;
- reviewer-facing idea-card drafts;
- prior-art overlap checking;
- identifying closest competing papers;
- generating method candidates to be tested by Research OS gates.

### 4.2 ResearchStudio-Reel

Not relevant now.

Use only after a complete paper PDF exists and evidence freeze/writing/review stages have passed. It is for poster, video, blog, and reel assets after paper writing.

## 5. Initial ResearchStudio mode

Use ResearchStudio in read-only mode first.

Allowed:

- search web/literature sources;
- produce idea cards;
- produce prior-art collision reports;
- produce research-direction shortlist;
- propose experiment families;
- propose evaluation criteria.

Not allowed yet:

- modifying `Meta_Ours/`;
- modifying `dsmil-wsi/`;
- modifying evaluator scripts;
- modifying dataset splits or labels;
- launching new training runs;
- writing final paper prose;
- adding unverified citations to a manuscript;
- importing generated BibTeX without verification.

Reason:

- `Meta_Ours` currently has uncommitted/untracked state.
- The root repository has gitlink/submodule issues.
- The current blocker is validation-only temperature scaling and risk-coverage evidence, not another uncontrolled method expansion.

## 6. Proposed ResearchStudio pipeline

### Phase 1 — Paper-Search

Goal: build a verified seed literature set around WSI MIL reliability and selective prediction.

Suggested queries:

```text
whole slide image multiple instance learning calibration
whole slide image MIL uncertainty estimation
selective prediction histopathology classification
risk coverage medical image classification
abstention whole slide image classification
calibration multiple instance learning pathology
foundation model features WSI calibration reliability
state space model multiple instance learning pathology
Mamba MIL whole slide image classification
protocol evaluation audit whole slide image MIL
entropy routing multiple instance learning reliability
conformal prediction histopathology whole slide image
```

Expected ResearchStudio output:

- deduplicated paper list;
- closest papers per topic;
- venue/year/source metadata;
- relevance notes;
- links or identifiers when available.

Research OS mapping:

- `literature_list.md`
- `literature-matrix.md`
- future `references.bib` only after verification

### Phase 2 — Idea-Spark

Goal: generate candidate Q1 directions that are implementable under this project's data/code constraints.

Input direction prompt:

```text
We have an empirical WSI MIL project on TCGA-ESCA, TCGA-ESCA-152, TCGA-Lung, and related diagnostic protocol families. GRACE-style learned reliability routing and clean GRACE-Reg did not support a positive method-superiority claim. Current evidence is strongest for pre-GRACE Ours-GMMamba/HIER on TCGA-ESCA, while Lung and GRACE runs expose ranking/calibration/selective-prediction trade-offs. Propose reviewer-defensible Q1 research directions for rebuilding the method direction around protocol-aware reliability, calibration, selective prediction, risk-coverage, uncertainty, post-hoc reliability, or foundation-feature MIL reliability. Avoid broad SOTA claims. Each idea must be falsifiable, implementable, and compatible with validation-only calibration and fold/protocol separation.
```

Required idea-card fields:

```text
- Title
- One-sentence problem
- Bottleneck in prior work
- Proposed method or analysis mechanism
- Why this is not just another MIL architecture
- Required datasets/protocol families
- Required baselines
- Primary metrics
- Calibration/selective-prediction metrics
- Minimum pass/fail gate
- Failure modes
- Prior-art collision risks
- Compute estimate
- Code risk
- Evidence needed before Q1 claim
```

Expected ResearchStudio output:

- 3 to 5 idea cards;
- ranking by defensibility, novelty risk, feasibility, and evidence fit;
- one recommended primary direction and one fallback.

Research OS mapping:

- `paper_brief.md`
- `hypothesis_registry.md`
- `research_direction.md`
- `contribution_contract.md` later, only after prior-art and user confirmation

### Phase 3 — Scoop-Check

Goal: reject or revise candidate ideas with high prior-art overlap.

For each idea card, run a novelty/prior-art overlap check using:

```text
problem statement + claimed mechanism + intended contribution + target evaluation protocol
```

Required verdict fields:

```text
- overlap level: Low / Medium / High / Critical
- closest prior works
- what the closest work already covers
- what remains different, if anything
- whether difference is method, evaluation, dataset, protocol, or analysis
- whether the idea should proceed, revise, or reject
```

Research OS mapping:

- `prior_art_competition_table.md`
- `novelty_risk_report.md`
- `literature-matrix.md`

### Phase 4 — Research OS selection

Goal: select one primary direction for formal Research OS gating.

Decision criteria:

- novelty threat is not Critical, or there is a clear differentiation strategy;
- feasibility fits current code/data/prediction artifacts;
- can be tested without uncontrolled changes to protected files;
- has a measurable TRC;
- can honestly incorporate existing negative GRACE evidence;
- does not rely on unverifiable claims or unlogged results.

Output:

- selected HYP candidate;
- fallback HYP candidate;
- reject list with reasons;
- decision log entry.

### Phase 5 — Target Result Contract

Goal: convert selected direction into pass/fail criteria before new confirmatory experiments.

Minimum TRC dimensions:

```text
- AUROC/AUPRC non-inferiority or improvement gate
- calibrated ECE10/Brier/NLL gate after validation-only temperature scaling
- risk-coverage gate at 70%, 80%, 90%, 95%, and AURC
- protocol-family separation gate
- fold-level robustness gate
- baseline coverage gate
- forbidden claims if fail
```

Research OS mapping:

- `target_result_contract.md`
- `experiment_plan.md`

### Phase 6 — Bounded experiment loop

Goal: test only the selected, approved direction.

Run order should prioritize analysis from existing predictions before new training:

1. recover validation predictions;
2. perform validation-only temperature scaling;
3. generate risk-coverage tables/curves;
4. build protocol-family matrix;
5. only then consider new lightweight proxy experiments;
6. only after proxy pass consider full training.

All outputs must be logged to:

- `experiments/registry/`
- `research_os/results.tsv`
- `research_os/evidence_ledger.md`
- `research_os/experiment_notes.md`
- `research_os/failed_runs.md` if fail/crash

## 7. Candidate Q1 method-direction families to ask ResearchStudio to compare

### Candidate A — Post-hoc selective reliability for WSI MIL

Core idea:

Use validation-only calibration plus uncertainty/risk scoring to improve selective prediction without modifying MIL training.

Potential mechanisms:

- temperature scaling;
- margin/entropy/confidence score;
- calibrated risk score;
- conformal-style abstention if supported by prior art and data.

Strength:

- lower compute;
- directly addresses current blocker;
- less risk than another GRACE training path.

Risk:

- may be seen as analysis-only unless method contribution is precise;
- novelty may be weak if prior work already covers WSI selective prediction.

### Candidate B — Protocol-aware reliability benchmark for WSI MIL

Core idea:

Show that reliability and selective prediction conclusions change across Direct/P1/P5/P6/GRACE-like protocol families, requiring protocol-separated evaluation.

Strength:

- fits current evidence;
- honestly uses negative GRACE diagnostics;
- may be valuable as an audit/benchmark paper.

Risk:

- Q1 method venues may want stronger algorithmic novelty;
- needs strong literature gap and careful framing.

### Candidate C — Group-aware reliability score without learned routing

Core idea:

Replace failed learned GRACE routing with a non-learned or weakly learned group disagreement score used only for post-hoc ranking/abstention/calibration, not for changing bag predictions during training.

Strength:

- salvages useful diagnostic insight from GRACE failures;
- avoids routing-induced ranking degradation.

Risk:

- must prove it does not degrade AUROC/AUPRC;
- may still fail on Lung/RCC;
- needs careful prior-art check on group uncertainty/disagreement.

### Candidate D — Foundation-feature reliability stress test

Core idea:

Compare reliability/selective prediction across WSI feature backbones and MIL heads, separating representation effects from MIL architecture effects.

Strength:

- Q1-relevant if foundation encoders are central;
- may reveal a stronger, defensible contribution.

Risk:

- requires consistent predictions for multiple encoders/methods;
- compute and provenance burden may be high.

### Candidate E — Calibration-preserving MIL objective

Core idea:

Train a MIL model with a calibration-aware or selective-risk-aware objective, but with strict ranking preservation gates.

Strength:

- more algorithmic/method-like;
- more attractive for Q1 method framing if it works.

Risk:

- highest compute and failure risk;
- current GRACE evidence warns that calibration-looking objectives can harm ranking/AUPRC/NLL;
- should only be attempted after Candidates A-C clarify evidence.

## 8. Initial recommendation

Recommended primary ResearchStudio search direction:

```text
Post-hoc and protocol-aware selective reliability for WSI MIL
```

Recommended fallback direction:

```text
Protocol-aware reliability benchmark/audit for WSI MIL
```

Defer for now:

```text
New learned routing or calibration-aware training objectives
```

Reason:

- The current active blocker is validation-only temperature scaling.
- Existing GRACE-family training evidence is negative or diagnostic-only.
- A post-hoc/protocol-aware path can use current predictions first and avoid uncontrolled method-code edits.
- If the post-hoc path produces strong, validated risk-coverage evidence, then a method extension can be designed with better constraints.

## 9. Prompt pack for ResearchStudio-Idea

### 9.1 Paper-Search prompt

```text
Search for recent and high-impact papers on whole-slide image multiple instance learning, calibration, uncertainty estimation, selective prediction, abstention, risk-coverage, conformal prediction, and protocol/evaluation audits in computational pathology. Include papers on WSI foundation model features if they evaluate reliability, calibration, or uncertainty. Return a deduplicated list with title, year, venue/source, URL/identifier, relevance, and which of these axes it covers: WSI MIL, calibration, selective prediction, risk-coverage, uncertainty, protocol audit, foundation features.
```

### 9.2 Idea-Spark prompt

```text
Generate 3-5 reviewer-defensible Q1 research idea cards for an empirical WSI MIL project. Context: prior GRACE-style learned reliability routing, clean GRACE-Reg/no-routing, and uniform identity-control did not support a broad positive method-superiority claim. The strongest current evidence is pre-GRACE Ours-GMMamba/HIER on TCGA-ESCA; TCGA-Lung is mixed/stress-test evidence; GRACE results are negative diagnostic evidence. The new direction should focus on protocol-aware reliability, calibration, selective prediction, risk-coverage, uncertainty, post-hoc reliability, or foundation-feature MIL reliability. Avoid SOTA claims and avoid ideas that require uncontrolled evaluator/split changes. Each idea must include method mechanism, novelty risk, evidence needed, metrics, pass/fail gate, compute risk, and failure modes.
```

### 9.3 Scoop-Check prompt

```text
Check this WSI MIL reliability/selective-prediction idea for prior-art collision. Identify closest prior works, overlap level, what they already cover, what remains different, and whether the idea should proceed, revise, or reject. Treat novelty claims conservatively. If the idea is only an application of known calibration/selective prediction to WSI MIL, say so and suggest a stronger differentiation if possible.
```

## 10. Output acceptance criteria

ResearchStudio outputs are acceptable for import into Research OS only if they include:

- source identifiers for literature claims;
- explicit uncertainty or TODO markers for unsupported statements;
- implementation assumptions;
- metrics and pass/fail gates;
- closest-prior-work list;
- feasibility risks;
- clear distinction between hypothesis and evidence.

Reject or revise ResearchStudio outputs if they:

- claim novelty without sources;
- claim SOTA or superiority without logged results;
- ignore Lung/negative GRACE evidence;
- suggest editing protected evaluator/split files;
- depend on missing labels or unavailable predictions;
- require compute beyond current budget without a proxy path.

## 11. Next safe action

Run a read-only ResearchStudio-Idea cycle outside the main code path:

1. Paper-Search using the query pack above.
2. Idea-Spark to generate 3-5 candidate idea cards.
3. Scoop-Check each idea card.
4. Import only verified summaries into Research OS artifacts.
5. Ask the user to select one primary direction before any experiment or method-code edit.

No new training or method-code editing should begin until one direction is approved and a target-result contract is locked.
