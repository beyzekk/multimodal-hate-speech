# Benchmark Commands

This file used to list individual, hand-run training commands (mixed-language
`xlm-roberta-base` baselines, single train/val/test splits). That approach is
superseded: every model/index combination is now driven by two scripts under
one consistent, resumable, 10-fold protocol.

Use these instead:

- **Setup, data prep, and the full command sequence**: `PROJECT_SETUP.md`
- **10-fold protocol, rationale, and experiment matrix**: `docs/KFOLD_PROTOCOL.md`
- **Run everything**: `./scripts/run_kfold_text_stage.sh all all` and
  `./scripts/run_kfold_multimodal_stage.sh all all`
- **Check progress / resume after an interruption**:
  `python scripts/report_kfold_progress.py`

Per-model results live under `results/kfold/<experiment_name>/kfold_summary.md`.
The full matrix's results are also written up in
`results/language_specific_benchmark_summary.md`.
