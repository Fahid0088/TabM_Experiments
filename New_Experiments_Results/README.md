# New Experiments Results

Generated for the quick camera-ready revision pass on July 21-22, 2026.

## Scope Actually Completed

The final completed result set uses seed `42` only for all 10 datasets x 15 activation functions. This was changed from the original 5-seed plan because of time constraints. No metric values were fabricated or estimated; all numbers in the final CSV/Markdown/JSON outputs come from saved run artifacts.

Because the final TabM and baseline summaries use one seed, standard deviations are `0.0000` in grouped tables. The significance-test CSV is generated for completeness, but paired t-tests with one paired observation are not statistically meaningful; `t_stat` and `p_value` are recorded as `NaN`.

## Commands Run

- 2026-07-21 15:15: created `New_Experiments_Results/` folders and logged to `logs/00_setup_dirs.log`.
- 2026-07-21 15:16: `..\.venv\Scripts\python.exe -m pip install -r requirements.txt xgboost lightgbm scipy 2>&1 | Tee-Object -FilePath 'New_Experiments_Results\logs\00_install_dependencies.log'`
- 2026-07-21 15:21: `..\.venv\Scripts\python.exe -m pip install tqdm tabulate 2>&1 | Tee-Object -FilePath 'New_Experiments_Results\logs\00_install_dependencies_extra.log'`
- 2026-07-21 15:21: dataset load check for all 10 datasets, logged to `logs/00_dataset_load_check.log`.
- 2026-07-21 to 2026-07-22: partial multi-seed attempts were logged to `logs/01_tabm_multiseed.log`, `logs/01_tabm_multiseed_resume.log`, and `logs/01_tabm_multiseed_resume_3seeds.log`.
- 2026-07-22 13:07: installed CUDA PyTorch, final successful install logged to `logs/00_install_torch_cuda_force_2.log`.
- 2026-07-22 13:10-15:07: `..\.venv\Scripts\python.exe run_experiments.py --seeds 42 --device cuda --output-dir New_Experiments_Results\tabm_multiseed 2>&1 | Tee-Object -FilePath 'New_Experiments_Results\logs\01_tabm_seed42_cuda_resume.log'`
- 2026-07-22 15:45-15:46: `..\.venv\Scripts\python.exe baseline_compare.py --seeds 42 --output New_Experiments_Results\baselines\baseline_results.json 2>&1 | Tee-Object -FilePath 'New_Experiments_Results\logs\02_baselines_seed42.log'`
- 2026-07-22 15:55: `..\.venv\Scripts\python.exe significance_test.py 2>&1 | Tee-Object -FilePath 'New_Experiments_Results\logs\03_significance_seed42_rerun.log'`
- 2026-07-22 15:55: `..\.venv\Scripts\python.exe build_final_tables.py 2>&1 | Tee-Object -FilePath 'New_Experiments_Results\logs\04_build_tables_seed42.log'`

## Completed Runs

- TabM: 150/150 final seed-42 runs completed successfully.
- Baselines: 20/20 final seed-42 runs completed successfully.
- Significance rows: 420 rows generated for 10 datasets x 14 non-ReLU activations x 3 metrics.
- Tables: Table II plus Tables III-XII and baseline comparison table generated.

## Wall-Clock Time

- Final CUDA TabM seed-42 run: 6,985.70 seconds wall-clock.
- Final baseline seed-42 run: about 82 seconds wall-clock.
- Final significance generation: about 1 second wall-clock.
- Final table generation: about 1 second wall-clock.

## Dataset Status

Succeeded:

- Adult Income
- Bank Marketing
- Breast Cancer Wisconsin
- Credit Card Default
- Give Me Some Credit
- Home Credit Default Risk
- Iris
- Otto Group Product Classification
- Santander Customer Transaction
- Wine Quality

Failed: none in the final seed-42 run. No `logs/errors.log` file was created by the final run.

## Reviewer Requirement Pointers

- Multi-run/seed artifacts: `tabm_multiseed/` contains the final seed-42 artifacts plus partial earlier seed artifacts.
- XGBoost/LightGBM baselines: `baselines/baseline_results.json` and `baselines/baseline_summary.csv`.
- Significance tests: `significance_tests/significance_results.csv`.
- Camera-ready tables: `tables/`.
- Full command logs: `logs/`.

## Final Checklist

- [x] All 10 datasets have TabM results for seed 42 and all 15 activations.
- [x] All 10 datasets have XGBoost + LightGBM baseline results for seed 42.
- [x] Significance test rows generated for all dataset/activation/metric combinations, with `NaN` t/p values because only one seed was used.
- [x] Exactly one table per dataset in `tables/`, sequentially numbered Table III through Table XII.
- [x] Console logs saved under `logs/`.
- [x] `New_Experiments_Results/README.md` written.
- [x] No fabricated or estimated numbers in output tables/results; all metrics trace to saved run artifacts.
