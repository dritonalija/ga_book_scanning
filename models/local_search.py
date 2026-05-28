import random
import time

from models.tweaks import Tweaks


class LocalSearch:
    LOCAL_SEARCH_OPERATOR_WEIGHTS = {
        "swap_signed": 1.0,
        "swap_signed_with_unsigned": 3.0,
        "swap_neighbor_libraries": 1.0,
        "insert_library": 2.0,
        "coverage_exchange": Tweaks.DEFAULT_WEIGHTS["coverage_exchange"],
        "paired_choice_flip": Tweaks.DEFAULT_WEIGHTS["paired_choice_flip"],
    }

    @staticmethod
    def _weighted_methods(data):
        available = dict(Tweaks.get_tweak_methods())
        weights = Tweaks.instance_adjusted_weights(
            LocalSearch.LOCAL_SEARCH_OPERATOR_WEIGHTS,
            data,
        )
        weighted = [
            (label, available[label], weight)
            for label, weight in weights.items()
            if label in available and weight > 0.0
        ]
        if not weighted:
            raise ValueError("At least one local-search operator weight must be positive")
        return weighted

    @staticmethod
    def local_search(solution, data, time_limit=60.0):
        """
        Stochastic hill-climbing local search.

        Each iteration samples one operator, evaluates the resulting solution,
        and accepts only exact fitness improvements. Structured operators are
        activated by instance-specific weights for matching uniform instances.
        """
        start_time = time.time()
        best_solution = solution
        weighted = LocalSearch._weighted_methods(data)
        methods = [method for _label, method, _weight in weighted]
        weights = [weight for _label, _method, weight in weighted]

        while time.time() - start_time < time_limit:
            index = random.choices(range(len(methods)), weights=weights, k=1)[0]
            new_solution = methods[index](best_solution, data)
            if new_solution.fitness_score > best_solution.fitness_score:
                best_solution = new_solution

        return best_solution
