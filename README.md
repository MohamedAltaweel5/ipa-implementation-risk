# An Approach to Minimize Implementation Risks of New Business Processes Using Intelligent Process Automation

Code and results for the article:

> M. M. AbdAlnabi and S. Abdel Gaber, *An Approach to Minimize Implementation Risks of New
> Business Processes Using Intelligent Process Automation*, submitted to *Modelling* (MDPI), 2026.

The pipeline implements the article's three-phase framework on the emergency-department sepsis
pathway:

- **Phase I** — process discovery (Inductive Miner, PM4Py) and delay localisation;
- **Phase II** — deviation detection against the Surviving Sepsis Campaign 2021 guideline, candidate
  generation from the Reijers & Limam Mansar redesign heuristics, rule filtering and ex-ante reach (the weighted score is still computed but has been withdrawn from
  the article);
- **Phase III** — a patient-level, resource-independent, event-driven structural simulation of the
  available changes, with and without the assumption that one step waited for another.

All Phase III outputs are modelled timing changes, not empirically confirmed. The rules and the
benchmark mapping were written by the authors. After the analysis was complete, two clinicians
independently reviewed the rules, the mapping, ten proposed changes and the results; no rule or
result was changed because of their review (article, Sections 2.9 and 3.9).

## Two versions of the analysis

| | Code | Results |
| --- | --- | --- |
| **Current** | `src/phase2_diagnosis/` (`pipeline.py`), `src/phase3_des/`, `experiments/`, `config/redesign_conditions.yaml` | `runs/` |
| Version 1.0.0 (superseded) | `run_pipeline.py`, `src/phase3_simulation/` | `outputs/` |

The outputs of version 1.0.0 differ from the current results and are kept for comparison only.

## Event log

The pipeline uses the public **Sepsis Cases – Event Log** (Mannhardt, 2016; 4TU.ResearchData),
which is not redistributed here:

https://doi.org/10.4121/uuid:915d2bfb-7e84-49ad-a286-dc35f063a460

Download it, decompress it if needed, and place it at `data/Sepsis_Cases_-_Event_Log.xes`.

## Reproducing the current analysis

Python 3.9.23 is required.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests                                   # tests that need the event log skip without it
cd experiments
python p2_generate.py                          # Phase II: writes runs/p2_candidates_*/candidates.json
python p3_links.py ../runs/<p2_candidates run>/candidates.json    # every available change
python p3_swaps.py ../runs/<p2_candidates run>/candidates.json    # reversed orders
python e2_links.py ../runs/<p2_candidates run>/candidates.json    # held-out fidelity
python e7_links.py ../runs/<p2_candidates run>/candidates.json    # synthetic stress tests
```

Each run writes a new folder in `runs/` with a manifest: command, commit, configuration checksums,
event-log checksum and library versions. The runs reported in the article carry `afc8d03`
in their folder name; they were made on that commit of this repository. In `cohort.json` of that
set, two lists of case labels were replaced by their counts after the run. Commits named in the
other stored manifests belong to the development repository. Comments in some configuration files were edited for publication, so those
file checksums differ from the stored ones; the values are the same. Tables with one row per patient
are not included; the scripts rebuild them from the event log.

## Reproducing version 1.0.0

Python 3.9.23 is required.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests                # data checkpoints (log totals, scoping, baseline benchmark)
python run_pipeline.py      # writes outputs/results.json, outputs/figures/, outputs/models/
```

A full run takes under a minute. All stochastic steps use fixed seeds (fidelity splits
1, 7, 13, 42, 99, 123, 777, 2024; candidate replications 500–519), so the run is deterministic.

## Where the numbers of version 1.0.0 come from

Every value of that version is read from `outputs/results.json`; none is entered by hand.

| Version 1.0.0 | `results.json` key |
| --- | --- |
| Tables 2–3, baseline compliance | `prep` |
| Table 4, Figure 2 (discovered model) | `phase1.discovery` |
| Table 5, Figure 3 (delay localisation) | `phase1.bottlenecks` |
| Tables 6–7 (deviations against the benchmark) | `phase2.detection` |
| Tables 8–9 (candidates, filtering, scores) | `phase2.generation`, `phase2.filtering`, `phase2.scoring` |
| Table 10, Figure 5 (fidelity) | `phase3.stage1_fidelity` |
| Table 11 (two timing models) | `phase3.timing_model_comparison` |
| Table 12, Figure 6a (candidate evaluation, composite risk) | `phase3.stage2_evaluation.candidates[*]` |
| Table 13, Figure 6b (transfer gap) | `phase3.stage2_evaluation.candidates[*].transfer_gap` |
| Section 3.7 (validity controls) | `phase3.candidate_timing_sample_bias` |

Design decisions that differ from the original implementation specification are documented in
`DEVIATIONS.md`.

## Licence

Code: MIT (see `LICENSE`). The event log is subject to the 4TU.ResearchData terms of use.
