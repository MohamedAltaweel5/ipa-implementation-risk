# Simulation-validated process redesign with Intelligent Process Automation

Code and results for the article:

> M. M. AbdAlnabi and S. Abdel Gaber, *An Approach to Minimize Implementation Risks of New
> Business Processes Using Intelligent Process Automation*, submitted to *Modelling* (MDPI), 2026.

The pipeline implements the article's three-phase framework on the emergency-department sepsis
pathway:

- **Phase I** — process discovery (Inductive Miner, PM4Py) and delay localisation;
- **Phase II** — deviation detection against the Surviving Sepsis Campaign 2021 guideline, candidate
  generation from the Reijers & Limam Mansar redesign heuristics, rule filtering and goal-based scoring;
- **Phase III** — a fidelity-gated discrete-event simulation of the candidates.

All Phase III outputs are model-predicted, not empirically confirmed.

## Event log

The pipeline uses the public **Sepsis Cases – Event Log** (Mannhardt, 2016; 4TU.ResearchData),
which is not redistributed here:

https://doi.org/10.4121/uuid:915d2bfb-7e84-49ad-a286-dc35f063a460

Download it, decompress it if needed, and place it at `data/Sepsis_Cases_-_Event_Log.xes`.

## Reproducing the results

Python 3.9.23 is required.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests                # data checkpoints (log totals, scoping, baseline benchmark)
python run_pipeline.py      # writes outputs/results.json, outputs/figures/, outputs/models/
```

A full run takes under a minute. All stochastic steps use fixed seeds (fidelity splits
1, 7, 13, 42, 99, 123, 777, 2024; candidate replications 500–519), so the run is deterministic.

## Where the article's numbers come from

Every reported value is read from `outputs/results.json`; none is entered by hand.

| Article | `results.json` key |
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
