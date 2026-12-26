# Jupyter Notebooks

The project notebooks provide mathematical explanations and executable demonstrations
of the Monte Carlo Engine simulation and optimisation modules.

## Notebook collection

### Simulation

| Notebook | Subject |
|---|---|
| [Simulation core](https://github.com/Anonomousguy287/monte-carlo-engine/blob/main/notebooks/simulation/core.ipynb) | Configuration, random streams and workload batching |
| [Sampling](https://github.com/Anonomousguy287/monte-carlo-engine/blob/main/notebooks/simulation/sampling.ipynb) | Direct, inverse-transform, rejection and Markov-chain sampling |
| [Distributions](https://github.com/Anonomousguy287/monte-carlo-engine/blob/main/notebooks/simulation/distributions.ipynb) | Continuous, discrete and multivariate probability distributions |
| [Estimators](https://github.com/Anonomousguy287/monte-carlo-engine/blob/main/notebooks/simulation/estimators.ipynb) | Expectations, probabilities, integration and uncertainty |
| [Convergence](https://github.com/Anonomousguy287/monte-carlo-engine/blob/main/notebooks/simulation/convergence.ipynb) | Running statistics, error rates and convergence diagnostics |
| [Variance reduction](https://github.com/Anonomousguy287/monte-carlo-engine/blob/main/notebooks/simulation/variance_reduction.ipynb) | Antithetic variates, control variates and importance sampling |
| [Random walks](https://github.com/Anonomousguy287/monte-carlo-engine/blob/main/notebooks/simulation/random_walks.ipynb) | Brownian motion, geometric Brownian motion and SDE discretisation |
| [Parallel simulation](https://github.com/Anonomousguy287/monte-carlo-engine/blob/main/notebooks/simulation/parallel.ipynb) | Independent streams, aggregation and parallel Monte Carlo |

### Optimisation

| Notebook | Subject |
|---|---|
| [Optimisation foundations](https://github.com/Anonomousguy287/monte-carlo-engine/blob/main/notebooks/optimisation/base.ipynb) | Objectives, configurations, results and stopping criteria |
| [Gradient-based optimisation](https://github.com/Anonomousguy287/monte-carlo-engine/blob/main/notebooks/optimisation/gradient_based.ipynb) | Derivatives, line searches, adaptive and quasi-Newton methods |
| [Derivative-free optimisation](https://github.com/Anonomousguy287/monte-carlo-engine/blob/main/notebooks/optimisation/derivative_free.ipynb) | Simplex, evolutionary, swarm and surrogate-based methods |
| [Constrained optimisation](https://github.com/Anonomousguy287/monte-carlo-engine/blob/main/notebooks/optimisation/constrained.ipynb) | Bounds, penalties, barriers, KKT conditions and SQP |
| [Stochastic optimisation](https://github.com/Anonomousguy287/monte-carlo-engine/blob/main/notebooks/optimisation/stochastic.ipynb) | Noisy objectives, SPSA, sample averages and common random numbers |
| [Optimisation diagnostics](https://github.com/Anonomousguy287/monte-carlo-engine/blob/main/notebooks/optimisation/diagnostics.ipynb) | Gradient checks, stability, sensitivity and result comparison |

### Backend

- [Backend selection](https://github.com/Anonomousguy287/monte-carlo-engine/blob/main/notebooks/backend/backend_selection.ipynb) — selecting and comparing Python and C++ implementations.

## Running the notebooks

See the [repository notebook README](https://github.com/Anonomousguy287/monte-carlo-engine/blob/main/notebooks/README.md) for environment setup and JupyterLab instructions.

The notebooks use Python; Julia is not required.
To launch JupyterLab from the repository root:

```bash
uv sync --extra dev --group dev
uv run jupyter lab
```

Open the `notebooks/` directory and select the notebook you want to run.

The notebooks contain LaTeX mathematics in Markdown cells, rendered using MathJax in JupyterLab. Run Markdown cells to display formatted equations.

For reproducible numerical experiments, record the seed, sample size, backend and relevant software versions.
