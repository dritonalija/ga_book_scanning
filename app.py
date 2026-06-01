import argparse
import csv
import json
import os
import random
import time

from models import Parser
from models.genetic_solver import GeneticSolver
from models.initial_solution import InitialSolution
from models.parameter_sets import (
    DEFAULT_PARAMETER_SET_NAME,
    PARAMETER_SETS,
    parameter_values,
)
from models.solution import Solution

try:
    import numpy as np
except ImportError:
    np = None


OPERATOR_LABELS = [
    label
    for label, _weight in GeneticSolver.ORDER_OPERATOR_WEIGHTS
    if label not in GeneticSolver.STRUCTURED_OPERATOR_LABELS
]
OPERATOR_WEIGHT_KEYS = [f"op_{label}" for label in OPERATOR_LABELS]
DEFAULT_RANDOM_SEED = 54
SELECTION_WEIGHT_KEYS = [
    "selection_tournament_weight",
    "selection_roulette_weight",
    "selection_rank_weight",
]
SELECTION_PARAMETER_KEYS = SELECTION_WEIGHT_KEYS + ["selection_tournament_size"]
RUN_PARAMETER_KEYS = [
    "population_size",
    "generations",
    "time_limit",
    "mutation_steps",
    "init_max_time",
    "grasp_max_time",
    "grasp_rcl",
    "alphas",
    "mutation_prob",
    "crossover_rate",
    "immigrant_frac",
    "local_refine_steps",
    "elite_refine_interval",
    "elite_refine_count",
    "steady_state_ratio",
    "mutation_accept_worse_prob",
    "steady_state_offspring_factor",
    "initial_mutation_ratio",
    "mutation_screen_attempts",
    "mutation_exact_checks",
    "local_screen_attempts",
    "local_exact_checks",
] + SELECTION_PARAMETER_KEYS + OPERATOR_WEIGHT_KEYS


def compute_gap_to_bound(score, upper_bound):
    return ((upper_bound - score) / upper_bound * 100) if upper_bound > 0 else 0.0


def compute_improvement(initial, final):
    return ((final - initial) / initial * 100) if initial > 0 else 0.0


def write_summary_header(csv_writer):
    csv_writer.writerow([
        "instance",
        "initial_score",
        "final_score",
        "upper_bound",
        "gap_to_bound_pct",
        "elapsed_s",
        "running_elapsed_s",
        "improvement_pct",
        "running_total_initial",
        "running_total_final",
        "running_total_upper_bound",
        "running_total_gap_to_bound_pct",
        "running_total_improvement_pct",
    ])


def append_summary_row(csv_writer, file_name, elapsed_s, running_elapsed_s,
                       initial, final, upper_bound,
                       total_initial, total_final, total_upper_bound):
    csv_writer.writerow([
        file_name,
        initial,
        final,
        upper_bound,
        f"{compute_gap_to_bound(final, upper_bound):.6f}",
        f"{elapsed_s:.6f}",
        f"{running_elapsed_s:.6f}",
        f"{compute_improvement(initial, final):.6f}",
        total_initial,
        total_final,
        total_upper_bound,
        f"{compute_gap_to_bound(total_final, total_upper_bound):.6f}",
        f"{compute_improvement(total_initial, total_final):.6f}",
    ])


def default_summary_csv_path(input_dir, output_dir):
    input_name = os.path.basename(os.path.normpath(input_dir)) or "batch"
    return os.path.join(output_dir, f"batch_summary_{input_name}.csv")


def set_random_seed(seed):
    if seed is None:
        return
    random.seed(seed)
    if np is not None:
        np.random.seed(seed % (2 ** 32))


def write_convergence_csv(file_path, rows):
    if not file_path:
        return
    directory = os.path.dirname(file_path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    fieldnames = [
        "generation",
        "elapsed_sec",
        "best_fitness",
        "avg_fitness",
        "worst_fitness",
        "mode",
        "improved",
        "immigrant_frac",
    ]
    with open(file_path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_metrics_json(file_path, metrics):
    if not file_path:
        return
    directory = os.path.dirname(file_path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(file_path, "w") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)


def log_paths_for_instance(log_dir, input_path, input_root=None):
    if not log_dir:
        return None, None
    if input_root:
        name = os.path.splitext(os.path.relpath(input_path, input_root))[0]
    else:
        name = os.path.splitext(os.path.basename(input_path))[0]
    safe_name = name.replace("\\", "__").replace("/", "__")
    return (
        os.path.join(log_dir, f"{safe_name}_convergence.csv"),
        os.path.join(log_dir, f"{safe_name}_metrics.json"),
    )


def normalise_parameter_dict(raw_params):
    if "solver" in raw_params and "parameters" in raw_params["solver"]:
        raw_params = raw_params["solver"]["parameters"]
    elif "parameters" in raw_params:
        raw_params = raw_params["parameters"]

    params = dict(raw_params)
    params.pop("description", None)
    if "time_limit_sec" in params and "time_limit" not in params:
        params["time_limit"] = params.pop("time_limit_sec")

    operator_weights = params.pop("operator_weights", None)
    if isinstance(operator_weights, dict):
        for label, value in operator_weights.items():
            key = f"op_{label}"
            if key in OPERATOR_WEIGHT_KEYS:
                params[key] = value

    selection_weights = params.pop("selection_weights", None)
    if isinstance(selection_weights, dict):
        mapping = {
            "tournament": "selection_tournament_weight",
            "roulette": "selection_roulette_weight",
            "rank": "selection_rank_weight",
        }
        for label, key in mapping.items():
            if label in selection_weights:
                params[key] = selection_weights[label]

    allowed = set(RUN_PARAMETER_KEYS)
    return {key: value for key, value in params.items() if key in allowed}


def load_parameter_file(file_path):
    with open(file_path, "r") as params_file:
        return normalise_parameter_dict(json.load(params_file))


def resolve_run_parameters(args):
    params = parameter_values(args.parameter_set)
    if args.parameter_file:
        params.update(load_parameter_file(args.parameter_file))

    for key in RUN_PARAMETER_KEYS:
        value = getattr(args, key, None)
        if value is not None:
            params[key] = value

    return params


def operator_weights_from_params(params):
    return {
        label: params[f"op_{label}"]
        for label in OPERATOR_LABELS
        if f"op_{label}" in params
    }


def selection_weights_from_params(params):
    return {
        "tournament": params["selection_tournament_weight"],
        "roulette": params["selection_roulette_weight"],
        "rank": params["selection_rank_weight"],
    }


def load_seed_solution(seed_solution_path, data):
    with open(seed_solution_path, "r") as seed_file:
        lines = [line.rstrip("\n") for line in seed_file]

    if not lines:
        raise ValueError(f"Seed solution is empty: {seed_solution_path}")

    line_index = 0
    try:
        signed_count = int(lines[line_index])
    except ValueError as exc:
        raise ValueError("Seed solution first line must be the signed library count") from exc
    line_index += 1

    signed_libraries = []
    scanned_books_per_library = {}
    scanned_books = set()
    seen_libraries = set()
    day = 0
    score = 0

    for output_position in range(signed_count):
        if line_index + 1 >= len(lines):
            raise ValueError(
                f"Seed solution ended early while reading library {output_position}"
            )

        try:
            lib_id, book_count = map(int, lines[line_index].split())
        except ValueError as exc:
            raise ValueError(
                f"Invalid library header in seed solution: {lines[line_index].strip()}"
            ) from exc
        line_index += 1

        try:
            books = list(map(int, lines[line_index].split())) if book_count else []
        except ValueError as exc:
            raise ValueError(
                f"Invalid book list for library {lib_id} in seed solution"
            ) from exc
        line_index += 1

        if lib_id < 0 or lib_id >= data.num_libs:
            raise ValueError(f"Seed solution contains invalid library id {lib_id}")
        if lib_id in seen_libraries:
            raise ValueError(f"Seed solution repeats library {lib_id}")
        if len(books) != book_count:
            raise ValueError(
                f"Library {lib_id} declares {book_count} books but lists {len(books)}"
            )

        seen_libraries.add(lib_id)
        signup_days = data.lib_signup_days[lib_id]
        if day + signup_days >= data.num_days:
            raise ValueError(f"Library {lib_id} cannot finish signup in the seed solution")
        day += signup_days

        capacity = (data.num_days - day) * data.lib_books_per_day[lib_id]
        if book_count > capacity:
            raise ValueError(
                f"Library {lib_id} lists {book_count} books but can scan at most {capacity}"
            )

        library_books = set(data.lib_book_ids[lib_id])
        for book_id in books:
            if book_id < 0 or book_id >= data.num_books:
                raise ValueError(f"Seed solution contains invalid book id {book_id}")
            if book_id not in library_books:
                raise ValueError(
                    f"Book {book_id} is not available in seed library {lib_id}"
                )
            if book_id in scanned_books:
                raise ValueError(f"Seed solution scans book {book_id} more than once")
            scanned_books.add(book_id)
            score += data.scores[book_id]

        signed_libraries.append(lib_id)
        scanned_books_per_library[lib_id] = books

    unsigned_libraries = [
        lib_id for lib_id in range(data.num_libs) if lib_id not in seen_libraries
    ]
    return Solution(
        signed_libs=signed_libraries,
        unsigned_libs=unsigned_libraries,
        scanned_books_per_library=scanned_books_per_library,
        scanned_books=scanned_books,
        fitness_score=score,
    )


def solve_instance(
    input_path,
    output_path,
    population_size=100,
    generations=500,
    time_limit_sec=10 * 60,
    mutation_steps=5,
    init_max_time=120.0,
    alphas=None,
    grasp_rcl=0.1308,
    grasp_max_time=5.0,
    mutation_prob=0.39,
    crossover_rate=0.33,
    immigrant_frac=0.06,
    local_refine_steps=4,
    elite_refine_interval=5,
    elite_refine_count=2,
    steady_state_ratio=0.25,
    mutation_accept_worse_prob=0.08,
    steady_state_offspring_factor=0.55,
    initial_mutation_ratio=0.45,
    mutation_screen_attempts=0,
    mutation_exact_checks=2,
    local_screen_attempts=0,
    local_exact_checks=4,
    operator_weights=None,
    selection_weights=None,
    selection_tournament_size=10,
    seed_solution_path=None,
    seed_only=False,
    random_seed=DEFAULT_RANDOM_SEED,
    convergence_csv=None,
    metrics_json=None,
    verbose=True,
):
    total_start = time.time()
    set_random_seed(random_seed)
    if verbose:
        print(f"Computing {input_path}")

    parse_start = time.time()
    parser = Parser(input_path)
    instance = parser.parse()
    parse_elapsed = time.time() - parse_start

    seed_solution = None
    if seed_solution_path:
        seed_solution = load_seed_solution(seed_solution_path, instance)
        if verbose:
            print(
                f"Using seed solution: {seed_solution_path} "
                f"(score {seed_solution.fitness_score:,})"
            )

    initial_start = time.time()
    if seed_only and seed_solution is not None:
        initial_solutions = [seed_solution]
    else:
        initial_solutions = InitialSolution.generate_initial_solutions(
            instance,
            max_time=init_max_time,
            alphas=alphas,
            grasp_rcl=grasp_rcl,
            grasp_max_time=grasp_max_time,
            verbose=verbose,
        )
        if seed_solution is not None:
            initial_solutions = [seed_solution] + initial_solutions
            initial_solutions.sort(key=lambda solution: solution.fitness_score, reverse=True)
    initial_elapsed = time.time() - initial_start

    genetic_solver = GeneticSolver(
        initial_solution=initial_solutions[0],
        instance=instance,
        population_size=population_size,
        generations=generations,
        time_limit_sec=time_limit_sec,
        mutation_steps=mutation_steps,
        mutation_prob=mutation_prob,
        crossover_rate=crossover_rate,
        immigrant_frac=immigrant_frac,
        steady_state_ratio=steady_state_ratio,
        mutation_accept_worse_prob=mutation_accept_worse_prob,
        steady_state_offspring_factor=steady_state_offspring_factor,
        local_refine_steps=local_refine_steps,
        elite_refine_interval=elite_refine_interval,
        elite_refine_count=elite_refine_count,
        initial_mutation_ratio=initial_mutation_ratio,
        mutation_screen_attempts=mutation_screen_attempts,
        mutation_exact_checks=mutation_exact_checks,
        local_screen_attempts=local_screen_attempts,
        local_exact_checks=local_exact_checks,
        operator_weights=operator_weights,
        selection_weights=selection_weights,
        selection_tournament_size=selection_tournament_size,
        seed_solutions=initial_solutions,
        verbose=verbose,
    )

    ga_start = time.time()
    solution = genetic_solver.solve()
    ga_elapsed = time.time() - ga_start
    solution.initial_score = initial_solutions[0].fitness_score
    solution.upper_bound = instance.calculate_upper_bound()

    export_start = time.time()
    solution.export(output_path, verbose=verbose)
    export_elapsed = time.time() - export_start

    total_elapsed = time.time() - total_start
    metrics = {
        "input": input_path,
        "output": output_path,
        "random_seed": random_seed,
        "score": int(solution.fitness_score),
        "timings_sec": {
            "parse": round(parse_elapsed, 6),
            "initialization": round(initial_elapsed, 6),
            "ga": round(ga_elapsed, 6),
            "export": round(export_elapsed, 6),
            "total": round(total_elapsed, 6),
        },
        "solver": genetic_solver.get_run_metrics(),
    }
    write_convergence_csv(convergence_csv, genetic_solver.convergence)
    write_metrics_json(metrics_json, metrics)

    if verbose:
        print(f"Final score for {os.path.basename(input_path)}: {solution.fitness_score:,}")
        print(f"Elapsed time for {os.path.basename(input_path)}: {total_elapsed:.1f}s")
    return solution


def run_instances(
    input_dir="input",
    output_dir="output",
    population_size=100,
    generations=500,
    time_limit_sec=5 * 60,
    mutation_steps=5,
    init_max_time=120.0,
    alphas=None,
    grasp_rcl=0.1308,
    grasp_max_time=5.0,
    mutation_prob=0.39,
    crossover_rate=0.33,
    immigrant_frac=0.06,
    local_refine_steps=4,
    elite_refine_interval=5,
    elite_refine_count=2,
    steady_state_ratio=0.25,
    mutation_accept_worse_prob=0.08,
    steady_state_offspring_factor=0.55,
    initial_mutation_ratio=0.45,
    mutation_screen_attempts=0,
    mutation_exact_checks=2,
    local_screen_attempts=0,
    local_exact_checks=4,
    operator_weights=None,
    selection_weights=None,
    selection_tournament_size=10,
    random_seed=DEFAULT_RANDOM_SEED,
    log_dir=None,
    summary_csv=None,
    verbose=True,
    validate=False,
):
    if verbose:
        print(output_dir)
    results = []
    os.makedirs(output_dir, exist_ok=True)
    summary_csv = summary_csv or default_summary_csv_path(input_dir, output_dir)
    os.makedirs(os.path.dirname(summary_csv) or ".", exist_ok=True)
    total_initial = 0
    total_final = 0
    total_upper_bound = 0
    running_elapsed = 0.0

    with open(summary_csv, "w", newline="", encoding="utf-8") as summary_file:
        summary_writer = csv.writer(summary_file)
        write_summary_header(summary_writer)
        summary_file.flush()

        for root, _dirs, files in os.walk(input_dir):
            for file in sorted(files):
                if not file.endswith(".txt"):
                    continue
                input_path = os.path.join(root, file)
                relative_path = os.path.relpath(input_path, input_dir)
                output_path = os.path.join(output_dir, relative_path)
                convergence_csv, metrics_json = log_paths_for_instance(
                    log_dir,
                    input_path,
                    input_root=input_dir,
                )
                instance_started_at = time.time()
                solution = solve_instance(
                    input_path,
                    output_path,
                    population_size=population_size,
                    generations=generations,
                    time_limit_sec=time_limit_sec,
                    mutation_steps=mutation_steps,
                    init_max_time=init_max_time,
                    alphas=alphas,
                    grasp_rcl=grasp_rcl,
                    grasp_max_time=grasp_max_time,
                    mutation_prob=mutation_prob,
                    crossover_rate=crossover_rate,
                    immigrant_frac=immigrant_frac,
                    local_refine_steps=local_refine_steps,
                    elite_refine_interval=elite_refine_interval,
                    elite_refine_count=elite_refine_count,
                    steady_state_ratio=steady_state_ratio,
                    mutation_accept_worse_prob=mutation_accept_worse_prob,
                    steady_state_offspring_factor=steady_state_offspring_factor,
                    initial_mutation_ratio=initial_mutation_ratio,
                    mutation_screen_attempts=mutation_screen_attempts,
                    mutation_exact_checks=mutation_exact_checks,
                    local_screen_attempts=local_screen_attempts,
                    local_exact_checks=local_exact_checks,
                    operator_weights=operator_weights,
                    selection_weights=selection_weights,
                    selection_tournament_size=selection_tournament_size,
                    random_seed=random_seed,
                    convergence_csv=convergence_csv,
                    metrics_json=metrics_json,
                    verbose=verbose,
                )
                elapsed_s = time.time() - instance_started_at
                initial_score = getattr(solution, "initial_score", solution.fitness_score)
                final_score = solution.fitness_score
                upper_bound = getattr(solution, "upper_bound", 0)
                results.append((relative_path, final_score))
                total_initial += initial_score
                total_final += final_score
                total_upper_bound += upper_bound
                running_elapsed += elapsed_s
                append_summary_row(
                    summary_writer,
                    relative_path,
                    elapsed_s,
                    running_elapsed,
                    initial_score,
                    final_score,
                    upper_bound,
                    total_initial,
                    total_final,
                    total_upper_bound,
                )
                summary_file.flush()
                print(f"Updated summary CSV: {summary_csv}")
                if verbose:
                    print("----------------------")

    if validate:
        print("\nValidating all solutions...")
        from validator.multiple_validator import validate_all_solutions

        validate_all_solutions(input_dir=input_dir, output_dir=output_dir)

    if verbose:
        print("\nSummary of all instances:")
        print("-" * 50)
        print(f"{'Instance':<40} {'Score':>15}")
        print("-" * 50)
        for file, score in results:
            print(f"{file:<40} {score:>15,}")
        print("-" * 50)

    summary_file = os.path.join(output_dir, "summary_results.txt")
    with open(summary_file, "w") as f:
        f.write("Summary of all instances:\n")
        f.write("-" * 50 + "\n")
        f.write(f"{'Instance':<40} {'Score':>15}\n")
        f.write("-" * 50 + "\n")
        for file, score in results:
            f.write(f"{file:<40} {score:>15,}\n")
        f.write("-" * 50 + "\n")
    if verbose:
        print(f"\nSummary has been written to: {summary_file}")


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Run the GA Book Scanning solver with multi-seed initialization."
    )
    parser.add_argument("--input", "--file", dest="input", help="Single input instance path")
    parser.add_argument("--output", help="Single output solution path")
    parser.add_argument("--input-dir", default="input")
    parser.add_argument("--output-dir", default="output")
    parser.add_argument(
        "--parameter-set",
        choices=sorted(PARAMETER_SETS),
        default=DEFAULT_PARAMETER_SET_NAME,
        help="Named GA parameter set to use before CLI overrides",
    )
    parser.add_argument(
        "--parameter-file",
        help="JSON file with GA parameters; values override --parameter-set",
    )
    parser.add_argument("--population-size", type=int, default=None)
    parser.add_argument("--generations", type=int, default=None)
    parser.add_argument("--time-limit", type=float, default=None)
    parser.add_argument(
        "--mutation-steps",
        type=int,
        default=None,
        help="Number of mutation-neighborhood steps applied to selected offspring",
    )
    parser.add_argument("--init-max-time", type=float, default=None)
    parser.add_argument("--alphas", type=float, nargs="+", default=None)
    parser.add_argument("--grasp-rcl", type=float, default=None)
    parser.add_argument("--grasp-max-time", type=float, default=None)
    parser.add_argument(
        "--seed-solution",
        help="Existing output solution file to use as the primary GA seed",
    )
    parser.add_argument(
        "--seed-only",
        action="store_true",
        help="Use only --seed-solution and skip generated initial solutions",
    )
    parser.add_argument("--mutation-prob", type=float, default=None)
    parser.add_argument("--crossover-rate", type=float, default=None)
    parser.add_argument("--immigrant-frac", type=float, default=None)
    parser.add_argument("--local-refine-steps", type=int, default=None)
    parser.add_argument("--elite-refine-interval", type=int, default=None)
    parser.add_argument("--elite-refine-count", type=int, default=None)
    parser.add_argument("--steady-state-ratio", type=float, default=None)
    parser.add_argument("--mutation-accept-worse-prob", type=float, default=None)
    parser.add_argument("--steady-state-offspring-factor", type=float, default=None)
    parser.add_argument("--initial-mutation-ratio", type=float, default=None)
    parser.add_argument(
        "--mutation-screen-attempts",
        type=int,
        default=None,
        help="Screened mutation candidates per mutation step; 0 uses the automatic value",
    )
    parser.add_argument("--mutation-exact-checks", type=int, default=None)
    parser.add_argument(
        "--local-screen-attempts",
        type=int,
        default=None,
        help="Screened candidates per elite refinement step; 0 uses the automatic value",
    )
    parser.add_argument("--local-exact-checks", type=int, default=None)
    parser.add_argument("--selection-tournament-weight", type=float, default=None)
    parser.add_argument("--selection-roulette-weight", type=float, default=None)
    parser.add_argument("--selection-rank-weight", type=float, default=None)
    parser.add_argument("--selection-tournament-size", type=int, default=None)
    default_operator_weights = dict(GeneticSolver.ORDER_OPERATOR_WEIGHTS)
    for label in OPERATOR_LABELS:
        parser.add_argument(
            f"--op-{label.replace('_', '-')}",
            dest=f"op_{label}",
            type=float,
            default=None,
            help=(
                f"Weight for {label} mutation operator "
                f"(default: {default_operator_weights[label]})"
            ),
        )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help="Random seed for reproducible runs",
    )
    parser.add_argument(
        "--log-dir",
        help="Directory for per-instance convergence CSV and metrics JSON logs",
    )
    parser.add_argument(
        "--summary-csv",
        default=None,
        help=(
            "Path to batch summary CSV updated after each instance; "
            "defaults to <output-dir>/batch_summary_<input-folder>.csv"
        ),
    )
    parser.add_argument(
        "--convergence-csv",
        help="CSV path for single-run generation history",
    )
    parser.add_argument(
        "--metrics-json",
        help="JSON path for single-run timing and operator statistics",
    )
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate generated output. Requires the validator dependencies.",
    )
    return parser


def main():
    args = build_arg_parser().parse_args()
    verbose = not args.quiet
    run_params = resolve_run_parameters(args)
    operator_weights = operator_weights_from_params(run_params)
    selection_weights = selection_weights_from_params(run_params)

    if args.seed_only and not args.seed_solution:
        raise SystemExit("--seed-only requires --seed-solution")
    if args.seed_solution and not args.input:
        raise SystemExit("--seed-solution is supported only with --input/--file")
    if not args.input and (args.convergence_csv or args.metrics_json):
        raise SystemExit("--convergence-csv and --metrics-json are supported only with --input/--file")

    if args.input:
        output_path = args.output or os.path.join(
            args.output_dir,
            os.path.basename(args.input),
        )
        convergence_csv = args.convergence_csv
        metrics_json = args.metrics_json
        if args.log_dir and not (convergence_csv and metrics_json):
            default_convergence_csv, default_metrics_json = log_paths_for_instance(
                args.log_dir,
                args.input,
            )
            convergence_csv = convergence_csv or default_convergence_csv
            metrics_json = metrics_json or default_metrics_json
        solve_instance(
            args.input,
            output_path,
            population_size=run_params["population_size"],
            generations=run_params["generations"],
            time_limit_sec=run_params["time_limit"],
            mutation_steps=run_params["mutation_steps"],
            init_max_time=run_params["init_max_time"],
            alphas=run_params["alphas"],
            grasp_rcl=run_params["grasp_rcl"],
            grasp_max_time=run_params["grasp_max_time"],
            mutation_prob=run_params["mutation_prob"],
            crossover_rate=run_params["crossover_rate"],
            immigrant_frac=run_params["immigrant_frac"],
            local_refine_steps=run_params["local_refine_steps"],
            elite_refine_interval=run_params["elite_refine_interval"],
            elite_refine_count=run_params["elite_refine_count"],
            steady_state_ratio=run_params["steady_state_ratio"],
            mutation_accept_worse_prob=run_params["mutation_accept_worse_prob"],
            steady_state_offspring_factor=run_params["steady_state_offspring_factor"],
            initial_mutation_ratio=run_params["initial_mutation_ratio"],
            mutation_screen_attempts=run_params["mutation_screen_attempts"],
            mutation_exact_checks=run_params["mutation_exact_checks"],
            local_screen_attempts=run_params["local_screen_attempts"],
            local_exact_checks=run_params["local_exact_checks"],
            operator_weights=operator_weights,
            selection_weights=selection_weights,
            selection_tournament_size=run_params["selection_tournament_size"],
            seed_solution_path=args.seed_solution,
            seed_only=args.seed_only,
            random_seed=args.seed,
            convergence_csv=convergence_csv,
            metrics_json=metrics_json,
            verbose=verbose,
        )
        if args.validate:
            from validator.validator import validate_solution

            verdict = validate_solution(args.input, output_path, isConsoleApplication=True)
            print(f"Validation: {verdict}")
        return

    print("No --input provided. Running all instances.")
    run_instances(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        population_size=run_params["population_size"],
        generations=run_params["generations"],
        time_limit_sec=run_params["time_limit"],
        mutation_steps=run_params["mutation_steps"],
        init_max_time=run_params["init_max_time"],
        alphas=run_params["alphas"],
        grasp_rcl=run_params["grasp_rcl"],
        grasp_max_time=run_params["grasp_max_time"],
        mutation_prob=run_params["mutation_prob"],
        crossover_rate=run_params["crossover_rate"],
        immigrant_frac=run_params["immigrant_frac"],
        local_refine_steps=run_params["local_refine_steps"],
        elite_refine_interval=run_params["elite_refine_interval"],
        elite_refine_count=run_params["elite_refine_count"],
        steady_state_ratio=run_params["steady_state_ratio"],
        mutation_accept_worse_prob=run_params["mutation_accept_worse_prob"],
        steady_state_offspring_factor=run_params["steady_state_offspring_factor"],
        initial_mutation_ratio=run_params["initial_mutation_ratio"],
        mutation_screen_attempts=run_params["mutation_screen_attempts"],
        mutation_exact_checks=run_params["mutation_exact_checks"],
        local_screen_attempts=run_params["local_screen_attempts"],
        local_exact_checks=run_params["local_exact_checks"],
        operator_weights=operator_weights,
        selection_weights=selection_weights,
        selection_tournament_size=run_params["selection_tournament_size"],
        random_seed=args.seed,
        log_dir=args.log_dir,
        summary_csv=args.summary_csv,
        verbose=verbose,
        validate=args.validate,
    )


if __name__ == "__main__":
    main()
