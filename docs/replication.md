# Replication guide

## Environments

Use a separate working copy for a fresh run. Preserve the archived evidence. The statistical runner uses Git to record the commit. From the repository root, enter the working directory once before running any commands below.

```sh
cd replication
```

The reference experiment used Python 3.11.9 and PyTorch 2.6.0+cu124. The annual and expanded-grid work used Python 3.13.16 and PyTorch 2.11.0+cu130. Install the appropriate torch build separately. The environment files pin recorded core dependencies. Additional notebook and test tools are unpinned.

```sh
python -m pip install -r environments/reference.txt
python -m src.training.cli --help
python -m src.evaluation.cli --help
```

Use environments/sensitivity.txt in a separate environment for the later sensitivity runs. The matched-index experiments were distributed across devices. See environments/recorded.json for the package versions recorded at job export, including Optuna 5.0.0 and 5.1.0. These records describe the exporting processes and need not identify the runtime of every earlier trial. An identical seed alone does not guarantee bitwise reproduction.

## Reference pipeline

Prepare inputs as described in [DATA.md](data.md). Use the reference environment for these commands. The first two inspect eligibility and budgets. The full run is computationally intensive.

```sh
python -m src.training.cli audit
python -m src.training.cli dry-run
python -m src.training.cli run
python -m src.training.cli validate-artifacts
python -m src.evaluation.cli validate-inputs
python -m src.evaluation.cli run
python -m src.training.svr_sensitivity --workers 2
python -m src.evaluation.svr_sensitivity
```

The results tree holds machine-generated artefacts, while ../evidence contains the distributed results for comparison. Preserve the reference files through all later stages. The historical configuration under configs/protocol is read as text by the sensitivity coordinator.

## Sensitivity and inference

In the sensitivity environment, use the same working tree and reference predictions. The --download option requests missing Treasury and total-return inputs from the providers and then evaluates cash and dividend scenarios. Omit the option with a complete cache.

```sh
python -m src.sensitivity.v31_run check
python -m src.sensitivity.v31_run all --workers 2
python -m src.sensitivity.v31_cash --download
python -m src.inference.run_all --task audit
python -m src.inference.run_all --resume
```

The primary reference H1 and rolling tests use 4999 draws. Inference from saved paths uses 9999. Rejection frequencies across seeds reuse the same market history. CER income checks hold target exposures fixed. CER intervals are basic unstudentised intervals.

## Multi-seed selection and Russell 2000

Prepare Russell inputs after the cash cache is available. Stage A rescores the original S&P 500 fold-5 candidates on three tuning seeds. Stage B fits the original protocol on the Russell 2000. Use a CUDA-enabled environment for neural estimation.

```sh
python -m src.extensions.v32 preflight
python -m src.extensions.v32 all --device cuda --with-statistics
```

For previously merged predictions and their matching frozen inputs use `python -m src.extensions.v32_statistics`. The historical lock in configs/extensions/v3_2_lock.json includes hashes of input files and candidate records, including timing metadata. A fresh fit will normally differ. Preserve this lock. In a separate fresh-run copy only, rename it to v3_2_lock.archived.json before the first preflight to create a **new** design record. Never mix new and archived checkpoints or present a replacement lock as a match.

The module paths in this guide follow the public package layout. Generated output directories and local market input paths retain their historical names to match the archived manifests.

The module paths in this guide follow the public package layout. Generated output directories and local market input paths retain their historical names to match the archived manifests.

The local paths, hardware and runtime versions in stored manifests describe the original runs. Some jobs require those paths or strict configuration hashes to resume. Use a clean output tree for new experiments. The integration tests require prepared inputs. The lightweight evidence checks require only the included files.

```sh
python verify.py
python check_scores.py
python -m pytest tests/evaluation/test_math_and_edge_cases.py tests/inference/test_statistics.py
```

