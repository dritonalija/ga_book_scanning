import argparse
import contextlib
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from app import OPERATOR_LABELS, solve_instance  # noqa: E402


def build_arg_parser():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--population-size", type=int, default=100)
    parser.add_argument("--generations", type=int, default=500)
    parser.add_argument("--mutation-steps", type=int, default=5)
    parser.add_argument("--mutation-prob", type=float, default=0.39)
    parser.add_argument("--crossover-rate", type=float, default=0.33)
    parser.add_argument("--immigrant-frac", type=float, default=0.06)
    parser.add_argument("--local-refine-steps", type=int, default=4)
    parser.add_argument("--elite-refine-interval", type=int, default=5)
    parser.add_argument("--elite-refine-count", type=int, default=2)
    parser.add_argument("--steady-state-ratio", type=float, default=0.25)
    parser.add_argument("--mutation-accept-worse-prob", type=float, default=0.08)
    parser.add_argument("--steady-state-offspring-factor", type=float, default=0.55)
    parser.add_argument("--initial-mutation-ratio", type=float, default=0.45)
    parser.add_argument("--mutation-screen-attempts", type=int, default=0)
    parser.add_argument("--mutation-exact-checks", type=int, default=2)
    parser.add_argument("--local-screen-attempts", type=int, default=0)
    parser.add_argument("--local-exact-checks", type=int, default=4)
    parser.add_argument("--selection-tournament-weight", type=float, default=3.0)
    parser.add_argument("--selection-roulette-weight", type=float, default=2.0)
    parser.add_argument("--selection-rank-weight", type=float, default=1.0)
    parser.add_argument("--selection-tournament-size", type=int, default=10)
    for label in OPERATOR_LABELS:
        parser.add_argument(
            f"--op-{label.replace('_', '-')}",
            dest=f"op_{label}",
            type=float,
            default=None,
        )
    return parser


def resolve_instance(instance_arg):
    instance_path = Path(instance_arg)
    if not instance_path.is_absolute():
        instance_path = PROJECT_ROOT / instance_path
    return instance_path


def output_path_for_run(config_id, instance_id, seed, instance_path):
    try:
        safe_instance = str(instance_path.relative_to(PROJECT_ROOT)).replace("\\", "__")
    except ValueError:
        safe_instance = instance_path.name
    safe_instance = safe_instance.replace("/", "__").replace(":", "")
    output_dir = PROJECT_ROOT / "output" / "irace"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir / f"{config_id}_{instance_id}_{seed}_{safe_instance}"


def main():
    if len(sys.argv) < 5:
        print("Usage: target_runner.py CONFIG_ID INSTANCE_ID SEED INSTANCE [BOUND] [PARAMS...]", file=sys.stderr)
        print(1e100)
        return 1

    config_id = sys.argv[1]
    instance_id = sys.argv[2]
    seed = int(float(sys.argv[3]))
    instance_path = resolve_instance(sys.argv[4])
    rest = sys.argv[5:]
    time_limit = float(
        os.environ.get(
            "GA_IRACE_TIME_LIMIT",
            os.environ.get("IRACE_TIME_LIMIT", "300.0"),
        )
    )
    if rest and not rest[0].startswith("--"):
        time_limit = float(rest[0])
        rest = rest[1:]

    parser = build_arg_parser()
    args, unknown = parser.parse_known_args(rest)
    if unknown:
        print(f"Unknown target-runner parameters: {' '.join(unknown)}", file=sys.stderr)
        print(1e100)
        return 1

    operator_weights = {
        label: getattr(args, f"op_{label}")
        for label in OPERATOR_LABELS
        if getattr(args, f"op_{label}") is not None
    }
    selection_weights = {
        "tournament": args.selection_tournament_weight,
        "roulette": args.selection_roulette_weight,
        "rank": args.selection_rank_weight,
    }

    init_budget_ratio = float(os.environ.get("GA_IRACE_INIT_BUDGET_RATIO", "0.30"))
    init_budget_cap = float(
        os.environ.get(
            "GA_IRACE_INIT_BUDGET_CAP",
            os.environ.get("IRACE_INIT_BUDGET_CAP", "120.0"),
        )
    )
    init_max_time = float(
        os.environ.get(
            "GA_IRACE_INIT_MAX_TIME",
            min(time_limit * init_budget_ratio, init_budget_cap),
        )
    )
    grasp_max_time = float(os.environ.get("GA_IRACE_GRASP_MAX_TIME", "5.0"))
    output_path = output_path_for_run(config_id, instance_id, seed, instance_path)

    try:
        with contextlib.redirect_stdout(sys.stderr):
            solution = solve_instance(
                str(instance_path),
                str(output_path),
                population_size=args.population_size,
                generations=args.generations,
                time_limit_sec=time_limit,
                mutation_steps=args.mutation_steps,
                init_max_time=init_max_time,
                grasp_max_time=grasp_max_time,
                mutation_prob=args.mutation_prob,
                crossover_rate=args.crossover_rate,
                immigrant_frac=args.immigrant_frac,
                local_refine_steps=args.local_refine_steps,
                elite_refine_interval=args.elite_refine_interval,
                elite_refine_count=args.elite_refine_count,
                steady_state_ratio=args.steady_state_ratio,
                mutation_accept_worse_prob=args.mutation_accept_worse_prob,
                steady_state_offspring_factor=args.steady_state_offspring_factor,
                initial_mutation_ratio=args.initial_mutation_ratio,
                mutation_screen_attempts=args.mutation_screen_attempts,
                mutation_exact_checks=args.mutation_exact_checks,
                local_screen_attempts=args.local_screen_attempts,
                local_exact_checks=args.local_exact_checks,
                operator_weights=operator_weights or None,
                selection_weights=selection_weights,
                selection_tournament_size=args.selection_tournament_size,
                random_seed=seed,
                verbose=False,
            )
    except Exception as exc:
        print(f"Run failed: {exc}", file=sys.stderr)
        print(1e100)
        return 1

    print(-int(solution.fitness_score))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
