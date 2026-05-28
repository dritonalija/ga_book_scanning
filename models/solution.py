import os


class Solution:
    signed_libraries = []
    unsigned_libraries = []
    scanned_books_per_library = {}
    scanned_books = set()
    fitness_score = -1

    def __init__(
        self,
        signed_libs=None,
        unsigned_libs=None,
        scanned_books_per_library=None,
        scanned_books=None,
        fitness_score=-1,
    ):
        self.signed_libraries = signed_libs or []
        self.unsigned_libraries = unsigned_libs or []
        self.scanned_books_per_library = scanned_books_per_library or {}
        self.scanned_books = scanned_books or set()
        self.fitness_score = fitness_score

    def export(self, file_path, verbose=True):
        directory = os.path.dirname(file_path)
        if directory:
            os.makedirs(directory, exist_ok=True)

        with open(file_path, "w+") as ofp:
            ofp.write(f"{len(self.signed_libraries)}\n")
            for library in self.signed_libraries:
                books = self.scanned_books_per_library.get(library, [])
                ofp.write(f"{library} {len(books)}\n")
                ofp.write(" ".join(map(str, books)) + "\n")

        if verbose:
            print(f"Processing complete! Output written to: {file_path}")

    def describe(self, file_path="./output/output.txt"):
        with open(file_path, "w+") as lofp:
            lofp.write("Signed libraries: " + ", ".join(self.signed_libraries) + "\n")
            lofp.write("Unsigned libraries: " + ", ".join(self.unsigned_libraries) + "\n")
            lofp.write("\nScanned books per library:\n")
            for library_id, books in self.scanned_books_per_library.items():
                lofp.write(f"Library {library_id}: " + ", ".join(map(str, books)) + "\n")
            lofp.write("\nOverall scanned books: " + ", ".join(map(str, sorted(self.scanned_books))) + "\n")

    def calculate_fitness_score(self, scores):
        score = 0
        for book in self.scanned_books:
            score += scores[book]
        self.fitness_score = score
        return score

    @classmethod
    def from_order(cls, order, data):
        solution = cls()
        return solution.rebuild_from_order(order, data)

    def ordered_libraries(self):
        ordered = []
        seen = set()
        for lib_id in self.signed_libraries + self.unsigned_libraries:
            if lib_id in seen:
                continue
            seen.add(lib_id)
            ordered.append(lib_id)
        return ordered

    def rebuild_from_order(self, order, data):
        order = self._normalise_order(order, data)
        if hasattr(data, "to_flat_arrays") and hasattr(data, "rebuild_workspace"):
            return self._rebuild_fast(order, data)

        selected, capacities, raw_capacities, positions = self._feasible_libraries(
            order, data
        )
        scanned_per_lib, scanned_books, fitness_score = self._assign_books_sequential(
            selected, capacities, data
        )

        global_per_lib, global_books, global_score = self._assign_books_global(
            selected, capacities, positions, data
        )
        if global_score > fitness_score:
            scanned_per_lib = global_per_lib
            scanned_books = global_books
            fitness_score = global_score

        use_balanced = getattr(data, "use_balanced_assignment", None)
        if callable(use_balanced) and use_balanced():
            balanced_per_lib, balanced_books, balanced_score = (
                self._assign_books_balanced_global(selected, raw_capacities, data)
            )
            if balanced_score > fitness_score:
                scanned_per_lib = balanced_per_lib
                scanned_books = balanced_books
                fitness_score = balanced_score

        signed_libraries = [lib_id for lib_id in selected if scanned_per_lib.get(lib_id)]
        signed_set = set(signed_libraries)
        self.signed_libraries = signed_libraries
        self.unsigned_libraries = [lib_id for lib_id in order if lib_id not in signed_set]
        self.scanned_books_per_library = scanned_per_lib
        self.scanned_books = scanned_books
        self.fitness_score = fitness_score
        return self

    def _rebuild_fast(self, order, data):
        from models.evaluation import (
            fast_evaluate_detailed,
            fast_evaluate_detailed_balanced_global,
            fast_evaluate_detailed_global,
        )

        flat = data.to_flat_arrays()
        workspace = data.rebuild_workspace()
        order_len = len(order)
        if order_len:
            workspace["signed_buffer"][:order_len] = order
        signed_arr = workspace["signed_buffer"][:order_len]

        seq_score, seq_selected_count, seq_assigned_count = fast_evaluate_detailed(
            signed_arr,
            flat["libs_signup"],
            flat["libs_rate"],
            flat["books_flat"],
            flat["books_offsets"],
            flat["books_lengths"],
            flat["book_scores"],
            flat["total_days"],
            workspace["out_selected"],
            workspace["out_books"],
            workspace["out_book_libs"],
        )

        score = seq_score
        selected_count = seq_selected_count
        assigned_count = seq_assigned_count
        selected_arr = workspace["out_selected"]
        books_arr = workspace["out_books"]
        book_libs_arr = workspace["out_book_libs"]

        global_score, global_selected_count, global_assigned_count = (
            fast_evaluate_detailed_global(
                signed_arr,
                flat["libs_signup"],
                flat["libs_rate"],
                flat["lib_num_books"],
                flat["books_by_score"],
                flat["book_libs_flat"],
                flat["book_libs_offsets"],
                flat["book_libs_lengths"],
                flat["book_scores"],
                flat["total_days"],
                workspace["out_selected_global"],
                workspace["out_books_global"],
                workspace["out_book_libs_global"],
            )
        )
        if global_score > score:
            score = global_score
            selected_count = global_selected_count
            assigned_count = global_assigned_count
            selected_arr = workspace["out_selected_global"]
            books_arr = workspace["out_books_global"]
            book_libs_arr = workspace["out_book_libs_global"]

        use_balanced = getattr(data, "use_balanced_assignment", None)
        if callable(use_balanced) and use_balanced():
            balanced_score, balanced_selected_count, balanced_assigned_count = (
                fast_evaluate_detailed_balanced_global(
                    signed_arr,
                    flat["libs_signup"],
                    flat["libs_rate"],
                    flat["lib_num_books"],
                    flat["books_by_score"],
                    flat["book_libs_flat"],
                    flat["book_libs_offsets"],
                    flat["book_libs_lengths"],
                    flat["book_scores"],
                    flat["total_days"],
                    workspace["out_selected_balanced"],
                    workspace["out_books_balanced"],
                    workspace["out_book_libs_balanced"],
                )
            )
            if balanced_score > score:
                score = balanced_score
                selected_count = balanced_selected_count
                assigned_count = balanced_assigned_count
                selected_arr = workspace["out_selected_balanced"]
                books_arr = workspace["out_books_balanced"]
                book_libs_arr = workspace["out_book_libs_balanced"]

        scanned_per_lib = {}
        scanned_books = set()
        for idx in range(assigned_count):
            lib_id = int(book_libs_arr[idx])
            book_id = int(books_arr[idx])
            scanned_per_lib.setdefault(lib_id, []).append(book_id)
            scanned_books.add(book_id)

        signed_libraries = []
        for idx in range(selected_count):
            lib_id = int(selected_arr[idx])
            if scanned_per_lib.get(lib_id):
                signed_libraries.append(lib_id)

        signed_set = set(signed_libraries)
        self.signed_libraries = signed_libraries
        self.unsigned_libraries = [lib_id for lib_id in order if lib_id not in signed_set]
        self.scanned_books_per_library = scanned_per_lib
        self.scanned_books = scanned_books
        self.fitness_score = int(score)
        return self

    @staticmethod
    def _normalise_order(order, data):
        seen = set()
        normalised = []
        for lib_id in order:
            if lib_id in seen or lib_id < 0 or lib_id >= data.num_libs:
                continue
            seen.add(lib_id)
            normalised.append(lib_id)
        for lib_id in range(data.num_libs):
            if lib_id not in seen:
                normalised.append(lib_id)
        return normalised

    def _feasible_libraries(self, order, data):
        day = 0
        selected = []
        capacities = {}
        raw_capacities = {}
        positions = {}

        for position, lib_id in enumerate(order):
            library = data.libs[lib_id]
            signup_days = library.signup_days
            if day + signup_days >= data.num_days:
                continue
            day += signup_days
            remaining_days = data.num_days - day
            capacity = remaining_days * library.books_per_day
            if capacity <= 0:
                continue
            selected.append(lib_id)
            capacities[lib_id] = min(capacity, library.num_books)
            raw_capacities[lib_id] = capacity
            positions[lib_id] = position

        return selected, capacities, raw_capacities, positions

    def _assign_books_sequential(self, selected, capacities, data):
        scanned_per_lib = {lib_id: [] for lib_id in selected}
        scanned_books = set()
        fitness_score = 0

        for lib_id in selected:
            capacity = capacities[lib_id]
            taken = 0
            for book_id in self._library_book_ids(data, lib_id):
                if taken >= capacity:
                    break
                if book_id in scanned_books:
                    continue
                scanned_per_lib[lib_id].append(book_id)
                scanned_books.add(book_id)
                fitness_score += data.scores[book_id]
                taken += 1

        return scanned_per_lib, scanned_books, fitness_score

    def _assign_books_global(self, selected, capacities, positions, data):
        scanned_per_lib = {lib_id: [] for lib_id in selected}
        if not selected:
            return scanned_per_lib, set(), 0

        active = set(selected)
        remaining_capacity = {lib_id: capacities[lib_id] for lib_id in selected}
        remaining_candidates = {
            lib_id: len(self._library_book_ids(data, lib_id)) for lib_id in selected
        }
        fitness_score = 0

        for book_id in self._books_by_score(data):
            best_lib = None
            best_key = None
            for lib_id in data.book_libs[book_id]:
                if lib_id not in active or remaining_capacity[lib_id] <= 0:
                    continue
                key = (
                    min(remaining_candidates[lib_id], remaining_capacity[lib_id]),
                    remaining_capacity[lib_id],
                    -positions[lib_id],
                )
                if best_key is None or key > best_key:
                    best_key = key
                    best_lib = lib_id

            if best_lib is None:
                continue

            scanned_per_lib[best_lib].append(book_id)
            remaining_capacity[best_lib] -= 1
            fitness_score += data.scores[book_id]

            for lib_id in data.book_libs[book_id]:
                if lib_id in active:
                    remaining_candidates[lib_id] -= 1

        scanned_books = {
            book_id
            for books in scanned_per_lib.values()
            for book_id in books
        }
        return scanned_per_lib, scanned_books, fitness_score

    def _assign_books_balanced_global(self, selected, capacities, data):
        scanned_per_lib = {lib_id: [] for lib_id in selected}
        if not selected:
            return scanned_per_lib, set(), 0

        active = set(selected)
        remaining_capacity = {lib_id: capacities[lib_id] for lib_id in selected}
        fitness_score = 0

        for book_id in self._books_by_score(data):
            best_lib = None
            best_ratio = -1.0
            best_capacity = -1
            for lib_id in data.book_libs[book_id]:
                capacity = remaining_capacity.get(lib_id, 0)
                if lib_id not in active or capacity <= 0:
                    continue
                size = max(1, len(self._library_book_ids(data, lib_id)))
                ratio = capacity / size
                if ratio > best_ratio or (
                    ratio == best_ratio and capacity > best_capacity
                ):
                    best_ratio = ratio
                    best_capacity = capacity
                    best_lib = lib_id

            if best_lib is None:
                continue

            scanned_per_lib[best_lib].append(book_id)
            remaining_capacity[best_lib] -= 1
            fitness_score += data.scores[book_id]

        scanned_books = {
            book_id
            for books in scanned_per_lib.values()
            for book_id in books
        }
        return scanned_per_lib, scanned_books, fitness_score

    @staticmethod
    def _library_book_ids(data, lib_id):
        if hasattr(data, "lib_book_ids"):
            return data.lib_book_ids[lib_id]
        return [book.id for book in data.libs[lib_id].books]

    @staticmethod
    def _books_by_score(data):
        if hasattr(data, "books_by_score"):
            return data.books_by_score
        return sorted(range(data.num_books), key=lambda book_id: data.scores[book_id], reverse=True)

    def calculate_delta_fitness(self, data, new_book_id, removed_book_id=None):
        """
        Updates the fitness score after swapping a book between libraries.

        :param data: The instance data containing book scores.
        :param new_book_id: The ID of the newly scanned book in one library.
        :param removed_book_id: The ID of the book removed from the other library (if any).
        """
        current_fitness = self.fitness_score

        new_book_score = data.scores[new_book_id]

        if removed_book_id is not None:
            removed_book_score = data.scores[removed_book_id]
        else:
            removed_book_score = 0

        delta_fitness = new_book_score - removed_book_score
        updated_fitness = current_fitness + delta_fitness

        self.fitness_score = updated_fitness

    def shallow_copy(self, copy_scan_data=True):
        signed_libraries = self.signed_libraries.copy()
        unsigned_libraries = self.unsigned_libraries.copy()
        if copy_scan_data:
            scanned_books_per_library = {
                lib_id: books.copy()
                for lib_id, books in self.scanned_books_per_library.items()
            }
            scanned_books = self.scanned_books.copy()
        else:
            scanned_books_per_library = self.scanned_books_per_library
            scanned_books = self.scanned_books
        fitness_score = self.fitness_score

        return Solution(
            signed_libraries,
            unsigned_libraries,
            scanned_books_per_library,
            scanned_books,
            fitness_score,
        )

    def clone(self):
        return self.shallow_copy()
