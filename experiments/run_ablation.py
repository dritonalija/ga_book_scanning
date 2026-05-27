import argparse
import csv
import json
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app import solve_instance  # noqa: E402


DEFAULT_CONFIGS = [
    {"name": "default", "params": {}},
    {"name": "no_crossover", "params": {"crossover_rate": 0.0}},
    {
        "name": "no_elite_refine",
        "params": {"local_refine_steps": 0, "elite_refine_count": 0},
    },
    {"name": "no_immigrants", "params": {"immigrant_frac": 0.0}},
    {
        "name": "mutation_only",
        "params": {"crossover_rate": 0.0, "immigrant_frac": 0.0},
    },
]


def read_instances(file_path):
    instances = []
    with open(file_path, "r") as instance_file:
        for line in instance_file:
            line = line.strip()
            if line and not line.startswith("#"):
                instances.append(line)
    return instances


def read_configs(file_path):
    if not file_path:
        return DEFAULT_CONFIGS
    with open(file_path, "r") as config_file:
        return json.load(config_file)


def main():
    parser = argparse.ArgumentParser(description="Run GA ablation experiments.")
    parser.add_argument(
        "--instances-file",
        default="experiments/irace/instances.txt",
        help="Text file with one instance path per line",
    )
    parser.add_argument("--configs-json", help="Optional JSON config list")
    parser.add_argument("--output-dir", default="output/ablation")
    parser.add_argument("--time-limit", type=float, default=60.0)
    parser.add_argument("--init-max-time", type=float, default=5.0)
    parser.add_argument("--grasp-max-time", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-instances", type=int, help="Optional limit for quick pilot runs")
    args = parser.parse_args()

    instances = read_instances(PROJECT_ROOT / args.instances_file)
    if args.max_instances is not None:
        instances = instances[: max(0, args.max_instances)]
    configs = read_configs(PROJECT_ROOT / args.configs_json if args.configs_json else None)
    output_dir = PROJECT_ROOT / args.output_dir
    solution_dir = output_dir / "solutions"
    solution_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for config in configs:
        config_name = config["name"]
        params = config.get("params", {})
        for instance in instances:
            instance_path = PROJECT_ROOT / instance
            for repeat in range(args.repeats):
                run_seed = args.seed + repeat
                safe_instance = instance.replace("\\", "__").replace("/", "__")
                output_path = solution_dir / f"{config_name}_{repeat}_{safe_instance}"
                started = time.time()
                solution = solve_instance(
                    str(instance_path),
                    str(output_path),
                    time_limit_sec=args.time_limit,
                    init_max_time=args.init_max_time,
                    grasp_max_time=args.grasp_max_time,
                    random_seed=run_seed,
                    verbose=False,
                    **params,
                )
                elapsed = time.time() - started
                rows.append(
                    {
                        "config": config_name,
                        "instance": instance,
                        "repeat": repeat,
                        "seed": run_seed,
                        "score": int(solution.fitness_score),
                        "elapsed_sec": round(elapsed, 6),
                    }
                )
                print(
                    f"{config_name} {instance} repeat={repeat} score={solution.fitness_score}",
                    file=sys.stderr,
                )

    csv_path = output_dir / "ablation_results.csv"
    with open(csv_path, "w", newline="") as result_file:
        writer = csv.DictWriter(
            result_file,
            fieldnames=["config", "instance", "repeat", "seed", "score", "elapsed_sec"],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(csv_path)


if __name__ == "__main__":
    raise SystemExit(main())
