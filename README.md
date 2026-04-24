# Regression Discontinuity with Lee-Style Sharp and Fuzzy Designs

This assignment asks you to reproduce the core sharp and fuzzy regression discontinuity ideas from the `rdrobust` lecture materials in one reproducible Python pipeline.

## Learning goals

You will work with provided Lee-style sharp and fuzzy RD data generators, implement a triangular-kernel local linear RD estimator around the cutoff, compare naive treated-control mean differences with local RD estimates, and recover the fuzzy RD Wald ratio from reduced-form and first-stage jumps.

## Project structure

```text
regression_discontinuity_rdrobust/
├── .github/workflows/classroom.yml
├── config/assignment.json
├── input/
├── cleaned/
├── output/
├── report/solution.qmd
├── scripts/
│   ├── run_cleaning.py
│   ├── run_analysis.py
│   ├── run_pipeline.py
│   └── run_assignment.py
├── src/
│   ├── __init__.py
│   └── regression_discontinuity.py
├── tests/
│   ├── test_core.py
│   ├── test_report.py
│   └── test_workflow_modifiable.py
├── pyproject.toml
└── README.md
```

## Your tasks

All constants are defined in `config/assignment.json`. Use that file as the only source of configuration values.

The running variable is `s`, the cutoff is `c = 0`, and the sharp treatment indicator is
$$
z_i = 1\{s_i \geq c\}.
$$
In the Lee-style sharp design, the regression function is piecewise polynomial:
$$
\mu_{sharp}(s)=1\{s<0\}(0.48+1.27s+7.18s^2+20.21s^3+21.54s^4+7.33s^5)
+1\{s\geq 0\}(0.52+0.84s-3.00s^2+7.99s^3-9.01s^4+3.56s^5).
$$
The observed outcome is
$$
y_i = \mu_{sharp}(s_i) + u_i, \quad u_i \sim N(0, \sigma_u^2).
$$

In the fuzzy design, the observed treatment variable is `d`, not `z`. The outcome regression switches with `d`:
$$
\mu_{fuzzy}(s, d)=1\{d=0\}(0.48+1.27s+7.18s^2+20.21s^3+21.54s^4+7.33s^5)
+1\{d=1\}(0.72+0.84s-3.00s^2+7.99s^3-9.01s^4+3.56s^5).
$$
Treatment receipt follows the lecture design:
$$
d_i = 1\{\Phi^{-1}(0.3(0.5+0.5s_i)+0.6z_i) \geq \epsilon_i\}, \quad \epsilon_i \sim N(0,1).
$$
The fuzzy observed outcome is
$$
y_i = \mu_{fuzzy}(s_i, d_i) + u_i.
$$

The data-generating-process functions are already implemented for you in `src/regression_discontinuity.py` and are not graded. You only need to implement the estimator functions below.

```python
def triangular_kernel(u: np.ndarray) -> np.ndarray: ...
def local_linear_rdd(y: pd.Series | np.ndarray, s: pd.Series | np.ndarray, cutoff: float, bandwidth: float) -> float: ...
def estimate_sharp_rd(data: pd.DataFrame, cutoff: float, bandwidth: float, epsilon: float) -> dict[str, float]: ...
def estimate_fuzzy_rd(
    data: pd.DataFrame,
    cutoff: float,
    bandwidth: float,
    base_probability_scale: float,
    jump_probability: float,
    epsilon: float,
) -> dict[str, float]: ...
```

The cleaning stage already uses the provided `generate_sharp_rd_data` and `generate_fuzzy_rd_data` functions to create `cleaned/sharp_rd.csv` and `cleaned/fuzzy_rd.csv`. Your job starts from those generated datasets.

For context, the provided functions `lee_mu_sharp`, `lee_mu_fuzzy`, `generate_sharp_rd_data`, and `generate_fuzzy_rd_data` encode the mathematical objects above. They construct the regression functions, draw the running variable, define the cutoff-based indicator `z`, generate fuzzy treatment receipt `d`, and output the simulated datasets that your estimators will analyze.

`triangular_kernel` must implement the kernel-weight function
$$
K(u) = \max(1-|u|, 0).
$$
This function maps each normalized distance from the cutoff, `u = (s-c)/h`, into a nonnegative weight. Observations with `|u| > 1` receive weight zero, and observations closer to the cutoff receive larger weight.

`local_linear_rdd` must estimate the discontinuity at the cutoff by fitting separate weighted local linear regressions on the left and right:
$$
y_i = \alpha_- + \beta_-(s_i-c) + e_i \quad \text{for } s_i < c,
$$
$$
y_i = \alpha_+ + \beta_+(s_i-c) + e_i \quad \text{for } s_i \geq c,
$$
using triangular-kernel weights within bandwidth `h`. The function must return
$$
\hat{\tau}_{RD} = \hat{\alpha}_+ - \hat{\alpha}_-.
$$

`estimate_sharp_rd` must summarize the sharp design in three ways. First, compute the population jump at the cutoff from the provided regression function:
$$
\tau_{sharp} = \mu_{sharp}(c^+) - \mu_{sharp}(c^-).
$$
Second, compute the naive global treated-control difference:
$$
\bar{Y}_{Z=1} - \bar{Y}_{Z=0}.
$$
Third, compute the local linear RD estimate by calling your own `local_linear_rdd` on the observed outcome `y`. The function must return these three objects under the keys `true_jump`, `naive_difference_in_means`, and `local_linear_jump`.

`estimate_fuzzy_rd` must summarize the fuzzy design in both population and sample terms. At the population level, compute the reduced-form jump in outcomes,
$$
\tau_Y = \mu_{fuzzy}(c^+,1) - \mu_{fuzzy}(c^-,0),
$$
the first-stage jump in treatment probability at the cutoff,
$$
\tau_D = P(d=1 \mid s=c^+) - P(d=1 \mid s=c^-),
$$
and the implied local treatment effect
$$
\tau_{LATE} = \frac{\tau_Y}{\tau_D}.
$$
At the sample level, compute the naive treated-control reduced form and first stage using differences in means by `z`, form the naive Wald ratio, then compute the local reduced form and local first stage by applying `local_linear_rdd` separately to `y` and `d`. Finally, compute the local Wald ratio
$$
\hat{\tau}_{LATE}^{local} = \frac{\hat{\tau}_Y^{local}}{\hat{\tau}_D^{local}}.
$$
The function must return these quantities under the keys `true_itt_jump`, `true_first_stage_jump`, `true_late`, `naive_itt_y`, `naive_first_stage`, `naive_wald`, `local_linear_itt_y`, `local_linear_first_stage`, and `local_linear_late`.

Start by running `scripts/run_assignment.py` to generate `cleaned/sharp_rd.csv` and `cleaned/fuzzy_rd.csv`. After implementing all functions, run `scripts/run_pipeline.py` and complete `report/solution.qmd` using values from `output/results.json`.

## Workflow

Accept the GitHub Classroom invitation, clone your repository, and install dependencies with `uv sync`. Run `uv run python scripts/run_assignment.py` to generate the cleaned datasets. Implement the estimator functions in `src/regression_discontinuity.py`. Then run `uv run python scripts/run_pipeline.py`. Commit and push to `main`. Each push triggers `Autograding Tests` in GitHub Actions, and the newest score is recorded on GitHub Classroom.

## Grading policy

Grading checks correctness of the local linear RD implementation, correctness of the sharp and fuzzy RD summary quantities, required pipeline files, report rendering, and required result keys in `output/results.json`. The provided data-generating-process code is not a grading target.
