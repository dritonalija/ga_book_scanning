import argparse
import os

from models import Parser
from models.genetic_solver import GeneticSolver
from models.initial_solution import InitialSolution
from models.solution import Solution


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
    init_max_time=60.0,
    grasp_max_time=5.0,
    mutation_prob=0.39,
    crossover_rate=0.33,
    immigrant_frac=0.06,
    local_refine_steps=4,
    elite_refine_interval=5,
    elite_refine_count=2,
    seed_solution_path=None,
    seed_only=False,
    verbose=True,
):
    print(f"Computing {input_path}")
    parser = Parser(input_path)
    instance = parser.parse()
    seed_solution = None
    if seed_solution_path:
        seed_solution = load_seed_solution(seed_solution_path, instance)
        print(
            f"Using seed solution: {seed_solution_path} "
            f"(score {seed_solution.fitness_score:,})"
        )

    if seed_only and seed_solution is not None:
        initial_solutions = [seed_solution]
    else:
        initial_solutions = InitialSolution.generate_initial_solutions(
            instance,
            max_time=init_max_time,
            grasp_max_time=grasp_max_time,
            verbose=verbose,
        )
        if seed_solution is not None:
            initial_solutions = [seed_solution] + initial_solutions
            initial_solutions.sort(key=lambda solution: solution.fitness_score, reverse=True)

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
        local_refine_steps=local_refine_steps,
        elite_refine_interval=elite_refine_interval,
        elite_refine_count=elite_refine_count,
        seed_solutions=initial_solutions,
    )
    solution = genetic_solver.solve()
    solution.export(output_path)
    print(f"Final score for {os.path.basename(input_path)}: {solution.fitness_score:,}")
    return solution


def run_instances(
    input_dir="input",
    output_dir="output",
    population_size=100,
    generations=500,
    time_limit_sec=5 * 60,
    mutation_steps=5,
    init_max_time=60.0,
    grasp_max_time=5.0,
    mutation_prob=0.39,
    crossover_rate=0.33,
    immigrant_frac=0.06,
    local_refine_steps=4,
    elite_refine_interval=5,
    elite_refine_count=2,
    verbose=True,
    validate=False,
):
    print(output_dir)
    results = []
    os.makedirs(output_dir, exist_ok=True)

    for file in sorted(os.listdir(input_dir)):
        if not file.endswith(".txt"):
            continue
        input_path = os.path.join(input_dir, file)
        output_path = os.path.join(output_dir, file)
        solution = solve_instance(
            input_path,
            output_path,
            population_size=population_size,
            generations=generations,
            time_limit_sec=time_limit_sec,
            mutation_steps=mutation_steps,
            init_max_time=init_max_time,
            grasp_max_time=grasp_max_time,
            mutation_prob=mutation_prob,
            crossover_rate=crossover_rate,
            immigrant_frac=immigrant_frac,
            local_refine_steps=local_refine_steps,
            elite_refine_interval=elite_refine_interval,
            elite_refine_count=elite_refine_count,
            verbose=verbose,
        )
        results.append((file, solution.fitness_score))
        print("----------------------")

    if validate:
        print("\nValidating all solutions...")
        from validator.multiple_validator import validate_all_solutions

        validate_all_solutions(input_dir=input_dir, output_dir=output_dir)

    print("\nSummary of all instances:")
    print("-" * 50)
    print(f"{'Instance':<20} {'Score':>15}")
    print("-" * 50)
    for file, score in results:
        print(f"{file:<20} {score:>15,}")
    print("-" * 50)

    summary_file = os.path.join(output_dir, "summary_results.txt")
    with open(summary_file, "w") as f:
        f.write("Summary of all instances:\n")
        f.write("-" * 50 + "\n")
        f.write(f"{'Instance':<20} {'Score':>15}\n")
        f.write("-" * 50 + "\n")
        for file, score in results:
            f.write(f"{file:<20} {score:>15,}\n")
        f.write("-" * 50 + "\n")
    print(f"\nSummary has been written to: {summary_file}")


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Run the GA Book Scanning solver with multi-seed initialization."
    )
    parser.add_argument("--input", "--file", dest="input", help="Single input instance path")
    parser.add_argument("--output", help="Single output solution path")
    parser.add_argument("--input-dir", default="input")
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--population-size", type=int, default=100)
    parser.add_argument("--generations", type=int, default=500)
    parser.add_argument("--time-limit", type=float, default=10 * 60)
    parser.add_argument(
        "--mutation-steps",
        type=int,
        default=5,
        help="Number of mutation-neighborhood steps applied to selected offspring",
    )
    parser.add_argument("--init-max-time", type=float, default=60.0)
    parser.add_argument("--grasp-max-time", type=float, default=5.0)
    parser.add_argument(
        "--seed-solution",
        help="Existing output solution file to use as the primary GA seed",
    )
    parser.add_argument(
        "--seed-only",
        action="store_true",
        help="Use only --seed-solution and skip generated initial solutions",
    )
    parser.add_argument("--mutation-prob", type=float, default=0.39)
    parser.add_argument("--crossover-rate", type=float, default=0.33)
    parser.add_argument("--immigrant-frac", type=float, default=0.06)
    parser.add_argument("--local-refine-steps", type=int, default=4)
    parser.add_argument("--elite-refine-interval", type=int, default=5)
    parser.add_argument("--elite-refine-count", type=int, default=2)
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

    if args.seed_only and not args.seed_solution:
        raise SystemExit("--seed-only requires --seed-solution")
    if args.seed_solution and not args.input:
        raise SystemExit("--seed-solution is supported only with --input/--file")

    if args.input:
        output_path = args.output or os.path.join(
            args.output_dir,
            os.path.basename(args.input),
        )
        solve_instance(
            args.input,
            output_path,
            population_size=args.population_size,
            generations=args.generations,
            time_limit_sec=args.time_limit,
            mutation_steps=args.mutation_steps,
            init_max_time=args.init_max_time,
            grasp_max_time=args.grasp_max_time,
            mutation_prob=args.mutation_prob,
            crossover_rate=args.crossover_rate,
            immigrant_frac=args.immigrant_frac,
            local_refine_steps=args.local_refine_steps,
            elite_refine_interval=args.elite_refine_interval,
            elite_refine_count=args.elite_refine_count,
            seed_solution_path=args.seed_solution,
            seed_only=args.seed_only,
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
        population_size=args.population_size,
        generations=args.generations,
        time_limit_sec=args.time_limit,
        mutation_steps=args.mutation_steps,
        init_max_time=args.init_max_time,
        grasp_max_time=args.grasp_max_time,
        mutation_prob=args.mutation_prob,
        crossover_rate=args.crossover_rate,
        immigrant_frac=args.immigrant_frac,
        local_refine_steps=args.local_refine_steps,
        elite_refine_interval=args.elite_refine_interval,
        elite_refine_count=args.elite_refine_count,
        verbose=verbose,
        validate=args.validate,
    )


if __name__ == "__main__":
    main()
