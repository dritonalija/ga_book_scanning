"""Named GA parameter sets shared by the CLI and experiment tooling."""

from copy import deepcopy


ALPHA_POOLS = {
    "default": [0.5, 1.0, 1.5, 2.0],
    "explore": [0.4, 0.5, 0.75, 1.0, 1.5, 2.0],
}

DEFAULT_GA_PARAMS = {
    "population_size": 100,
    "generations": 500,
    "time_limit": 600.0,
    "mutation_steps": 5,
    "init_max_time": 120.0,
    "grasp_max_time": 5.0,
    "grasp_rcl": 0.1308,
    "alphas": ALPHA_POOLS["explore"],
    "mutation_prob": 0.39,
    "crossover_rate": 0.33,
    "immigrant_frac": 0.06,
    "local_refine_steps": 4,
    "elite_refine_interval": 5,
    "elite_refine_count": 2,
    "steady_state_ratio": 0.25,
    "mutation_accept_worse_prob": 0.08,
    "steady_state_offspring_factor": 0.55,
    "initial_mutation_ratio": 0.45,
    "mutation_screen_attempts": 0,
    "mutation_exact_checks": 2,
    "local_screen_attempts": 0,
    "local_exact_checks": 4,
    "selection_tournament_weight": 3.0,
    "selection_roulette_weight": 2.0,
    "selection_rank_weight": 1.0,
    "selection_tournament_size": 10,
    "op_swap_signed_with_unsigned": 2.4,
    "op_sampled_best_exchange": 2.2,
    "op_diversity_swap": 1.8,
    "op_critical_path_insert": 1.6,
    "op_block_reinsert": 1.4,
    "op_move_signed": 1.3,
    "op_reverse_segment": 1.0,
    "op_remove_library": 0.9,
    "op_swap_signed": 0.8,
    "op_insert_library": 0.8,
    "op_swap_neighbor_libraries": 0.5,
}


PARAMETER_SETS = {
    "default": {
        "description": "Baseline GA configuration used by the command-line defaults.",
        **DEFAULT_GA_PARAMS,
    },
    "irace": {
        "description": (
            "Slot for the best irace configuration. It starts from the baseline "
            "values and can be updated after a tuning run."
        ),
        **DEFAULT_GA_PARAMS,
    },
}


DEFAULT_PARAMETER_SET_NAME = "default"


def get_parameter_set(name):
    return deepcopy(PARAMETER_SETS[name])


def parameter_values(name):
    params = get_parameter_set(name)
    params.pop("description", None)
    return params
