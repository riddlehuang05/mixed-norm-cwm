# Mixed-norm cluster-weighted models

Replication materials for **Anisotropic Mixed-Norm γ-Divergence for Cluster-Weighted Models: Sensitivity, Overlap, and Breakdown** by Mingyu Huang (Yunnan University).

This repository contains the estimator, Gaussian sensitivity calculations, breakdown grid and paired Monte Carlo study. The simulation can be inspected without refitting any model.

## Start here

Use Python 3.12 in an isolated environment. From the repository root, run

~~~sh
python -m pip install -r requirements.txt
python verify.py
python -B -m unittest discover -s tests
~~~

The check reads [replicate losses](data/simulation.json), recomputes means and medians, and solves the linear program for LP-Mix. It checks 114 entries in Table 3 and 180 in Table S11. It also checks the sensitivity calculations and the breakdown grid. The reference runs used Python 3.12.10 on CPU.

## Map to the paper

| Result | Command | Reference |
| --- | --- | --- |
| Table 1, mixed and isotropic columns | python src/sensitivity.py | [Optimal exponents and sensitivity](tables/sensitivity.csv) |
| Table 1, Joint-t column | python src/joint_t.py | [Degrees of freedom and sensitivity](tables/joint_t.csv) |
| Table 3, nominal efficiency 0.85 | python src/simulation_tables.py | [Table 3](tables/table_3.tex) |
| Table S4, binary designs with free slopes | python src/breakdown.py | [120 designs](data/breakdown.json) |
| Table S11, both efficiency targets | python src/simulation_tables.py | [Table S11](tables/table_s11.tex) |

The [summary CSV](tables/slope_errors.csv) gives the mean, median, root mean squared error, Monte Carlo standard error and paired comparison with isotropic gamma for each method and setting. LP-Mix uses the six comparison methods and fits its weights to the four observed contamination settings.

In Table S11, all 500 slope errors enter each summary, including final iterates from fits that reached an iteration limit. In the convergence arrays, false denotes a fit without reported convergence. X-GMM+Huber has no joint convergence criterion. Its null entries are missing by design and should be excluded from failure counts.

## Fitting conventions

Both fitting interfaces report the maximized objective on the supplied data scale, elapsed seconds (runtime_sec) and iterations (n_iter). The diagonal solver also retains obj, the negative of objective, for compatibility. For a strict iteration cap in fit_mixed_norm_cwm, pass _respect_maxiter=True. Otherwise the optimizer allows at least 150 iterations, or 300 for full covariance with eight or more covariates.

## Additional results

- [Table 5](tables/prediction_stability.csv) · Prediction losses and slope drift on Miami Housing, Wine Quality and Auto MPG. Empty drift cells correspond to models or splits without a component-level perturbation estimate.
- [Table S8](tables/heavy_tails.csv) · Clean-sample cross-validation summaries. The fold counts differ across methods.
- [Table S10](data/dimensional_scaling.csv) · Individual slope errors, failure thresholds, iterations and solver status for 15 samples at each of three dimensions.

## Refit the simulation

To fit one clean sample first, run `python src/simulate.py --smoke --jobs 1`. For all five settings, run

~~~sh
python src/simulate.py --jobs 4
python src/collect.py
python src/simulation_tables.py --results-dir output
~~~

The full run fits 500 samples per setting. Each sample is shared across nine methods and two efficiency targets. X-GMM+Huber reuses one fit for both targets. The driver resumes from completed files in **output/full**. Use a fresh output directory after changing the model, solver or random seeds. The collector writes **output/simulation.json**, leaving the reference data unchanged. Allow about an hour or more depending on CPU and worker count. Optimizer paths and numerical results can vary by platform.

See the [sampling protocol](docs/design.md) and [calibration constants](src/calibration.json). Under minority leverage, a fitted plane can match the true slope while missing the intercept. The reported loss measures slope error.

## Data and software

[Benchmark sources](docs/data-sources.md) lists the public repositories for the applications. The application fits and the other supplementary analyses are outside the scope of these scripts. Third-party data retain their original terms.

The code is distributed under the [MIT license](LICENSE).
