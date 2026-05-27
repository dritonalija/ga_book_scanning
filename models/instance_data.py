import numpy as np

from models.evaluation import fast_evaluate_sequential_workspace, warmup_jit


class InstanceData:
    num_books = 0
    num_libs = 0
    num_days = 0
    scores = []
    libs = []
    book_libs = []
    upper_bound = 0

    def __init__(self, num_books, num_libs, num_days, scores, libs):
        self.num_books = num_books
        self.num_libs = num_libs
        self.num_days = num_days
        self.scores = scores
        self.libs = libs
        self.book_libs = [[] for _ in range(num_books)]
        self.lib_signup_days = [0] * num_libs
        self.lib_books_per_day = [0] * num_libs
        self.lib_num_books = [0] * num_libs
        self.lib_book_ids = [[] for _ in range(num_libs)]
        for i, lib in enumerate(libs):
            self.lib_signup_days[i] = lib.signup_days
            self.lib_books_per_day[i] = lib.books_per_day
            self.lib_num_books[i] = lib.num_books
            book_ids = [book.id for book in lib.books]
            self.lib_book_ids[i] = book_ids
            for book in lib.books:
                self.book_libs[book.id].append(i)
        self.books_by_score = sorted(
            range(num_books),
            key=lambda book_id: scores[book_id],
            reverse=True,
        )
        self.book_freq = [len(self.book_libs[book_id]) for book_id in range(num_books)]
        self.effective_scores = [
            scores[book_id] * (
                1.0 + 0.35 / (
                    self.book_freq[book_id] ** 0.5
                    if self.book_freq[book_id] > 0
                    else 1.0
                )
            )
            for book_id in range(num_books)
        ]
        self.top_raw_potential = [0.0] * num_libs
        self.top_rare_potential = [0.0] * num_libs
        self.cap_raw_potential = [0.0] * num_libs
        self.cap_rare_potential = [0.0] * num_libs
        self._build_potentials()
        self._flat_arrays = None
        self._screen_workspace = None
        self._rebuild_workspace = None
        self.to_flat_arrays()
        warmup_jit(self._flat_arrays)

    def describe(self):
        print('There are', self.num_books, "books", self.num_libs, "libraries", "and", self.num_days, "days for scanning")
        print('The scores of the books are', ','.join(str(x) for x in self.scores), "(in order)")

        print()

        for i,l in enumerate(self.libs):
            print(f'Library {l.id} has {l.num_books} books, the signup process takes {l.signup_days} days, and the library can ship {l.books_per_day} books per day.')
            print(f'The books in library {l.id}  are: ' + ', '.join(f'book {x}' for x in l.books[:-1]) + f', and book {l.books[-1]}.')
            
        print()

        for i,l in enumerate(self.book_libs):
            print(f'Book {i} Exists in Libraries:', ' and '.join(str(x) for x in l))
            
    def calculate_upper_bound(self):
        """Calculates the sum of scores of all unique books across all libraries."""
        unique_books = set()
        
        # Collect all unique book IDs
        for lib in self.libs:
            for book in lib.books:
                unique_books.add(book.id)  

        # Sum up their scores
        upper_bound = sum(self.scores[book_id] for book_id in unique_books)
        return upper_bound

    def _build_potentials(self):
        k_limit = 1000
        for lib_id in range(self.num_libs):
            book_ids = self.lib_book_ids[lib_id]
            top_limit = min(len(book_ids), k_limit)
            if top_limit > 0:
                top_slice = book_ids[:top_limit]
                self.top_raw_potential[lib_id] = float(
                    sum(self.scores[book_id] for book_id in top_slice)
                )
                self.top_rare_potential[lib_id] = float(
                    sum(self.effective_scores[book_id] for book_id in top_slice)
                )

            signup = self.lib_signup_days[lib_id]
            rate = self.lib_books_per_day[lib_id]
            cap_limit = min(
                len(book_ids),
                max(0, self.num_days - signup) * rate,
                k_limit,
            )
            if cap_limit > 0:
                cap_slice = book_ids[:cap_limit]
                self.cap_raw_potential[lib_id] = float(
                    sum(self.scores[book_id] for book_id in cap_slice)
                )
                self.cap_rare_potential[lib_id] = float(
                    sum(self.effective_scores[book_id] for book_id in cap_slice)
                )

    def potential_array(self, mode):
        if mode == "top_raw":
            return self.top_raw_potential
        if mode == "top_rare":
            return self.top_rare_potential
        if mode == "cap_raw":
            return self.cap_raw_potential
        if mode == "cap_rare":
            return self.cap_rare_potential
        raise ValueError(f"Unknown potential mode: {mode}")

    def fast_evaluate(self, signed_order):
        return self.screen_evaluate_sequential(signed_order)

    def screen_evaluate_sequential(self, signed_order):
        flat = self.to_flat_arrays()
        workspace = self.screen_workspace()
        order_len = len(signed_order)
        if order_len:
            workspace["signed_buffer"][:order_len] = signed_order
        signed_arr = workspace["signed_buffer"][:order_len]
        return int(
            fast_evaluate_sequential_workspace(
                signed_arr,
                flat["libs_signup"],
                flat["libs_rate"],
                flat["books_flat"],
                flat["books_offsets"],
                flat["books_lengths"],
                flat["book_scores"],
                flat["total_days"],
                workspace["scanned"],
                workspace["touched_books"],
            )
        )

    def screen_evaluate_sequential_python(self, signed_order):
        day = 0
        score = 0
        scanned = bytearray(self.num_books)
        used_libs = set()

        for lib_id in signed_order:
            if lib_id in used_libs or lib_id < 0 or lib_id >= self.num_libs:
                continue
            used_libs.add(lib_id)
            signup_days = self.lib_signup_days[lib_id]
            if day + signup_days >= self.num_days:
                continue
            day += signup_days
            capacity = (self.num_days - day) * self.lib_books_per_day[lib_id]
            if capacity <= 0:
                continue

            taken = 0
            for book_id in self.lib_book_ids[lib_id]:
                if not scanned[book_id]:
                    scanned[book_id] = 1
                    score += self.scores[book_id]
                    taken += 1
                    if taken >= capacity:
                        break

        return score

    def use_balanced_assignment(self):
        return self.num_libs <= 3000

    def to_flat_arrays(self):
        if self._flat_arrays is not None:
            return self._flat_arrays

        books_offsets = np.zeros(self.num_libs, dtype=np.int32)
        books_lengths = np.zeros(self.num_libs, dtype=np.int32)
        total_book_refs = sum(len(book_ids) for book_ids in self.lib_book_ids)
        books_flat = np.empty(max(1, total_book_refs), dtype=np.int32)
        offset = 0
        for lib_id, book_ids in enumerate(self.lib_book_ids):
            books_offsets[lib_id] = offset
            books_lengths[lib_id] = len(book_ids)
            if book_ids:
                books_flat[offset:offset + len(book_ids)] = book_ids
            offset += len(book_ids)

        book_libs_offsets = np.zeros(self.num_books, dtype=np.int32)
        book_libs_lengths = np.zeros(self.num_books, dtype=np.int32)
        total_book_lib_refs = sum(len(lib_ids) for lib_ids in self.book_libs)
        book_libs_flat = np.empty(max(1, total_book_lib_refs), dtype=np.int32)
        offset = 0
        for book_id, lib_ids in enumerate(self.book_libs):
            book_libs_offsets[book_id] = offset
            book_libs_lengths[book_id] = len(lib_ids)
            if lib_ids:
                book_libs_flat[offset:offset + len(lib_ids)] = lib_ids
            offset += len(lib_ids)

        self._flat_arrays = {
            "n_books": self.num_books,
            "n_libs": self.num_libs,
            "total_days": np.int32(self.num_days),
            "libs_signup": np.array(self.lib_signup_days, dtype=np.int32),
            "libs_rate": np.array(self.lib_books_per_day, dtype=np.int32),
            "lib_num_books": np.array(self.lib_num_books, dtype=np.int32),
            "book_scores": np.array(self.scores, dtype=np.int64),
            "books_by_score": np.array(self.books_by_score, dtype=np.int32),
            "books_flat": books_flat,
            "books_offsets": books_offsets,
            "books_lengths": books_lengths,
            "book_libs_flat": book_libs_flat,
            "book_libs_offsets": book_libs_offsets,
            "book_libs_lengths": book_libs_lengths,
        }
        return self._flat_arrays

    def screen_workspace(self):
        if self._screen_workspace is None:
            self._screen_workspace = {
                "signed_buffer": np.empty(max(1, self.num_libs), dtype=np.int32),
                "scanned": np.zeros(max(1, self.num_books), dtype=np.uint8),
                "touched_books": np.empty(max(1, self.num_books), dtype=np.int32),
            }
        return self._screen_workspace

    def rebuild_workspace(self):
        if self._rebuild_workspace is None:
            self._rebuild_workspace = {
                "signed_buffer": np.empty(max(1, self.num_libs), dtype=np.int32),
                "out_selected": np.empty(max(1, self.num_libs), dtype=np.int32),
                "out_books": np.empty(max(1, self.num_books), dtype=np.int32),
                "out_book_libs": np.empty(max(1, self.num_books), dtype=np.int32),
                "out_selected_global": np.empty(max(1, self.num_libs), dtype=np.int32),
                "out_books_global": np.empty(max(1, self.num_books), dtype=np.int32),
                "out_book_libs_global": np.empty(max(1, self.num_books), dtype=np.int32),
                "out_selected_balanced": np.empty(max(1, self.num_libs), dtype=np.int32),
                "out_books_balanced": np.empty(max(1, self.num_books), dtype=np.int32),
                "out_book_libs_balanced": np.empty(max(1, self.num_books), dtype=np.int32),
            }
        return self._rebuild_workspace

