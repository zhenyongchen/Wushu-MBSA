# V2 multimodal feature concatenation and related baselines

This source-only folder contains the fixed V2 UMONS pipeline, Pang reproduction, MIRFE, CoRe and MotionAGFormer adaptation code, and the UI-PRMD secondary validation code. It excludes the V4 and V5 research trees, generated results, datasets and checkpoints. The historical HFM comparator is excluded because it belongs to the V5 model code. The V2 result is MAE 0.608, RMSE 0.722 on the inferred Bafa cohort; this is an exploratory result, not a new evaluation.

## Install and run

Use Python 3.12, then `python -m pip install -r requirements-v2.txt`. For neural comparators, install PyTorch separately. From this folder run `python scripts/reproduce.py --track all --list` to see the ordered stages, then `python scripts/reproduce.py --track umons` and `python scripts/reproduce.py --track ui-prmd`. The runner downloads public archives, verifies hashes, audits data, trains V2 and UI-PRMD regressors, and tests saved predictions. It skips complete existing training stages.

## Baseline commands and prerequisites

`python -m src.reproduction.run_training_ensemble --cohort bafa` runs Pang. `python -m mbsa.run_matched_classical_adaptations --model mirfe` runs MIRFE. The MotionAGFormer branch needs the external pretrained representation cache; CoRe needs its external RegressTree implementation and CUDA. These external assets are not bundled, and their historical outputs cannot be recreated from this folder alone. See `mbsa/MODEL_AND_PROTOCOL.md` for cohort and comparability limits. The UI-PRMD score target is computed, not expert-rated Wushu.

## Checks

`python -m pytest -q tests/test_biomechanics.py mbsa/ui_prmd/test_ui_prmd.py tests/test_reproduce_workflow.py` runs data-independent tests. After data processing, run `python -m mbsa.verify_v2` and `python -m mbsa.ui_prmd.verify`. Dataset licenses apply to downloaded archives; this source bundle does not set a software license.
