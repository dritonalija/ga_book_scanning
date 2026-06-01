# Genetic Algorithm Book Scanning Solver

This repository contains a Genetic Algorithm (GA) solver for the Google Hash Code Book Scanning problem. The implementation is built for repeatable experimentation: it supports deterministic seeds, configurable parameter sets, structured run logs, iRace tuning, and ablation experiments.

## Table Of Contents

- [Datasets](#datasets)
- [Solver Overview](#solver-overview)
- [Evaluation And Acceleration](#evaluation-and-acceleration)
- [Installation](#installation)
- [Command-Line Usage](#command-line-usage)
- [Parameter Sets](#parameter-sets)
- [Logging And Reproducibility](#logging-and-reproducibility)
- [External Seed Solutions](#external-seed-solutions)
- [iRace Tuning](#irace-tuning)
- [Ablation Experiments](#ablation-experiments)
- [Outputs](#outputs)
- [Project Structure](#project-structure)
- [References](#references)

## Datasets

The `input/` directory is organized into four benchmark groups.

| Folder | Instances | Purpose |
|---|---:|---|
| `input/google_hashcode/` | 5 | Official Google Hash Code Book Scanning instances |
| `input/real_world/` | 45 | Generated instances with real-world-style size profiles |
| `input/seed_based/` | 135 | Seed-controlled generated instances for repeatable experiments |
| `input/synthetic/` | 139 | Synthetic training and evaluation pool |

Batch mode walks input folders recursively and preserves relative paths in the output directory.

## Solver Overview

The solver represents each candidate as an ordered library permutation. A full solution rebuild determines which libraries are signed and which books each signed library scans.

High-level flow:

```text
1. Parse the instance.
2. Generate several constructive seed solutions.
3. Build the first GA population from seeds and small mutations.
4. Repeat until generation or time limit:
   - select parents
   - apply order crossover
   - apply weighted mutation operators
   - optionally refine elite solutions
   - inject immigrants to maintain diversity
   - keep the best solution through elitism
5. Export the best valid solution.
```

Initial construction currently includes sorted, heap-greedy, fill-ratio, rarity-aware, noisy, static, branch-fill, and GRASP-style constructors. Candidate orders are first screened with a fast score, and the strongest candidates are rebuilt exactly.

Main GA components:

- parent selection through weighted tournament, roulette, and rank strategies
- order crossover over complete library permutations
- weighted mutation operator pool
- proxy screening before exact child rebuilds
- generational phase followed by steady-state phase
- adaptive immigrant fraction during stagnation
- optional elite refinement

Mutation operators currently exposed for tuning:

- `swap_signed_with_unsigned`
- `sampled_best_exchange`
- `diversity_swap`
- `critical_path_insert`
- `block_reinsert`
- `move_signed`
- `reverse_segment`
- `remove_library`
- `swap_signed`
- `insert_library`
- `swap_neighbor_libraries`

The solver also includes the conditional uniform-instance operators `coverage_exchange` and `paired_choice_flip`. They are not part of the GA/iRace tuning space, are automatically disabled on non-uniform instances, and use the same ILS implementation and instance-adjusted weighting in local refinement. Bulk offspring mutation skips them so regular generation progress is not blocked.

## Evaluation And Acceleration

Evaluation is implemented around fixed library orders:

- fast sequential screening for candidate filtering
- exact rebuild with sequential assignment
- global assignment decoder
- balanced global decoder for smaller library counts

`numba` is used when available to speed up high-frequency scoring and rebuild operations. If `numba` is not installed, the solver still runs through Python fallbacks, but large experiments will be slower.

## Installation

Recommended Python version: `3.10+`.

Install the main dependencies:

```bash
pip install -r requirements.txt
```

For immutable experiment reporting, save the exact environment after setup:

```bash
pip freeze > requirements-lock.txt
```

Validator dependencies are only required when running with `--validate`.

## Command-Line Usage

Single instance:

```bash
python app.py --input input/google_hashcode/e_so_many_books.txt --output output/e_so_many_books.txt
```

Single instance with a fixed time limit and seed:

```bash
python app.py --input input/google_hashcode/e_so_many_books.txt --output output/e_so_many_books.txt --time-limit 600 --seed 123
```

Batch run over all dataset folders:

```bash
python app.py --input-dir input --output-dir output
```

During a batch run, a live summary CSV is updated after each instance. By default it is written as
`<output-dir>/batch_summary_<input-folder>.csv`; use `--summary-csv` to choose a custom path.

Batch run over one dataset group:

```bash
python app.py --input-dir input/google_hashcode --output-dir output/google_hashcode --time-limit 600
```

Validate a single exported solution:

```bash
python app.py --input input/google_hashcode/e_so_many_books.txt --output output/e_so_many_books.txt --validate
```

Quiet mode for automated runs:

```bash
python app.py --input input/google_hashcode/e_so_many_books.txt --output output/e_so_many_books.txt --quiet
```

## Parameter Sets

Named parameter sets are defined in `models/parameter_sets.py`.

| Set | Purpose |
|---|---|
| `default` | Current baseline GA configuration |
| `irace` | Slot for the best tuned GA configuration after an iRace run |

Use a named set:

```bash
python app.py --input input/google_hashcode/e_so_many_books.txt --output output/e_default.txt --parameter-set default
python app.py --input input/google_hashcode/e_so_many_books.txt --output output/e_tuned.txt --parameter-set irace
```

Load parameters from JSON:

```bash
python app.py --input input/google_hashcode/e_so_many_books.txt --output output/e_json.txt --parameter-file output/logs/e_metrics.json
```

Parameter precedence:

```text
1. selected parameter set
2. JSON parameter file
3. explicit command-line flags
```

Example with a final override:

```bash
python app.py --input input/google_hashcode/e_so_many_books.txt --output output/e_override.txt --parameter-set irace --mutation-prob 0.8
```

Core tunable groups:

| Group | Parameters |
|---|---|
| Run control | `population_size`, `generations`, `time_limit`, `seed` |
| Initial construction | `init_max_time`, `alphas`, `grasp_rcl`, `grasp_max_time` |
| GA rates | `mutation_prob`, `crossover_rate`, `immigrant_frac` |
| Mutation depth | `mutation_steps`, `mutation_screen_attempts`, `mutation_exact_checks` |
| Elite refinement | `local_refine_steps`, `local_screen_attempts`, `local_exact_checks` |
| Steady-state search | `steady_state_ratio`, `steady_state_offspring_factor` |
| Acceptance | `mutation_accept_worse_prob` |
| Selection | `selection_tournament_weight`, `selection_roulette_weight`, `selection_rank_weight`, `selection_tournament_size` |
| Operators | all `op_*` mutation weights |

The complete iRace tuning surface is listed in `experiments/irace/parameters.txt`.

## Logging And Reproducibility

The default seed is `54`, matching the ILS experiments. Use `--seed` to choose a different deterministic random stream.

Write logs for a single instance:

```bash
python app.py --input input/google_hashcode/e_so_many_books.txt --output output/e_so_many_books.txt --seed 123 --log-dir output/logs
```

Explicit log paths are also supported:

```bash
python app.py --input input/google_hashcode/e_so_many_books.txt --output output/e_so_many_books.txt --convergence-csv output/logs/e_convergence.csv --metrics-json output/logs/e_metrics.json
```

Convergence CSV columns:

```text
generation, elapsed_sec, best_fitness, avg_fitness, worst_fitness, mode, improved, immigrant_frac
```

Metrics JSON contains:

- input and output paths
- random seed
- final score
- parsing, initialization, GA, export, and total timing
- effective parameter values
- operator statistics
- crossover statistics
- generation count and stop reason

For production and benchmark runs, keep the following fixed and recorded:

- git commit or archive hash
- Python version
- dependency lock file
- exact command or parameter set
- seed list
- instance list
- raw solution files
- convergence and metrics logs

## External Seed Solutions

Use an existing output file as the primary seed:

```bash
python app.py --input input/google_hashcode/e_so_many_books.txt --output output/e_from_seed.txt --seed-solution output/e_so_many_books.txt
```

Skip generated initial solutions and use only the supplied seed:

```bash
python app.py --input input/google_hashcode/e_so_many_books.txt --output output/e_seed_only.txt --seed-solution output/e_so_many_books.txt --seed-only
```

The seed file is parsed and validated against the input instance before the GA starts.

## iRace Tuning

iRace configuration lives under `experiments/irace/`.

| File | Role |
|---|---|
| `parameters.txt` | Declares the GA parameter search space |
| `scenario.txt` | Full tuning scenario |
| `scenario-test.txt` | Reduced smoke scenario |
| `instances.txt` | Training instances used during tuning |
| `instances-test.txt` | Hold-out instances for elite testing |
| `target_runner.py` | Adapter called by iRace for one candidate and one instance |
| `irace_output/` | Output directory for iRace artifacts |

Current full scenario:

| Setting | Value |
|---|---:|
| `maxExperiments` | 5000 |
| `seed` | 54 |
| `parallel` | 6 |
| `sampleInstances` | 1 |
| `testNbElites` | 5 |
| training instances | 256 |
| test instances | 68 |

Run the reduced smoke scenario first:

```bash
irace --scenario experiments/irace/scenario-test.txt
```

Run the full scenario:

```bash
irace --scenario experiments/irace/scenario.txt
```

If your installation uses the R entry point instead of the `irace` executable:

```bash
Rscript -e "library(irace); irace(scenario=readScenario('experiments/irace/scenario.txt'))"
```

The target runner returns the negative score because iRace minimizes cost and this solver maximizes score. Normal solver logs are redirected away from stdout so iRace receives a single numeric value.

Default tuning budgets:

| Budget | Default |
|---|---:|
| Candidate run time | 300 seconds |
| Initial construction cap | `min(30% of candidate time, 120s)` |
| GRASP construction budget | 5 seconds |

Budget override environment variables:

| Variable | Meaning |
|---|---|
| `GA_IRACE_TIME_LIMIT` | Candidate time limit |
| `GA_IRACE_INIT_BUDGET_RATIO` | Initial construction budget as a fraction of candidate time |
| `GA_IRACE_INIT_BUDGET_CAP` | Maximum initial construction budget |
| `GA_IRACE_INIT_MAX_TIME` | Explicit initial construction budget |
| `GA_IRACE_GRASP_MAX_TIME` | GRASP construction budget |

Manual target-runner smoke test:

```bash
python experiments/irace/target_runner.py 1 1 123 input/real_world/B100_L9_D18.txt 5 --population-size 8 --generations 2
```

Recommended tuning workflow:

1. Run the target-runner smoke test.
2. Run `scenario-test.txt`.
3. Run `scenario.txt`.
4. Extract the best elite configuration.
5. Add the values to the `irace` set in `models/parameter_sets.py`, or save them as JSON.
6. Re-run a validation subset at the final evaluation budget.
7. Run final experiments only after the tuned set is fixed.

Do not retune on hold-out results.

## Ablation Experiments

The ablation runner compares the default configuration against reduced variants such as no crossover, no elite refinement, no immigrants, and mutation-only.

Run the default ablation suite:

```bash
python experiments/run_ablation.py --time-limit 60 --repeats 3
```

Run a small pilot:

```bash
python experiments/run_ablation.py --time-limit 5 --repeats 1 --max-instances 3
```

Default output:

```text
output/ablation/ablation_results.csv
```

Use ablation results to support implementation decisions, not to choose final tuned parameters after hold-out evaluation.

## Outputs

Solution files use the official output format:

```text
number_of_signed_libraries
library_id number_of_books
book_id book_id ...
...
```

When logging is enabled, each instance also receives:

```text
<instance>_convergence.csv
<instance>_metrics.json
```

Batch summaries are written to:

```text
<output-dir>/summary_results.txt
```

## Project Structure

```text
.
|-- app.py
|-- experiments/
|   |-- irace/
|   |   |-- instances.txt
|   |   |-- instances-test.txt
|   |   |-- parameters.txt
|   |   |-- scenario.txt
|   |   |-- scenario-test.txt
|   |   `-- target_runner.py
|   `-- run_ablation.py
|-- input/
|   |-- google_hashcode/
|   |-- real_world/
|   |-- seed_based/
|   `-- synthetic/
|-- models/
|   |-- evaluation.py
|   |-- genetic_solver.py
|   |-- initial_solution.py
|   |-- instance_data.py
|   |-- parameter_sets.py
|   |-- selection_strategies.py
|   `-- solution.py
`-- validator/
    |-- multiple_validator.py
    `-- validator.py
```

## References

Luke, S. (2014). *Essentials of Metaheuristics* (2nd ed., Version 2.1). George Mason University. https://cs.gmu.edu/~sean/book/metaheuristics/

Google Hash Code 2020 Book Scanning problem statement and official benchmark instances.
