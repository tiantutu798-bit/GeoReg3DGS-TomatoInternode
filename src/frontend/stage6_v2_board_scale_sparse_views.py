"""Run the frozen scale kernels while skipping KNN comparisons with no two neighbors."""
from stage6_board_scale import main, normalized
import stage6_board_scale as scale


class SafeKnnMatcher:
    def __init__(self, matcher):
        self.matcher = matcher
        self.skipped = 0

    def knnMatch(self, query, target, k):
        # A Lowe ratio test is undefined for one or zero neighbors.
        if query is None or target is None or len(query) == 0 or len(target) < k:
            self.skipped += 1
            return []
        return self.matcher.knnMatch(query, target, k=k)


def install():
    prior = normalized.identify
    legacy = scale.identify
    counters = []

    def wrapped(norm):
        def identify(*args):
            values = list(args)
            index = 2 if norm else 3
            matcher = SafeKnnMatcher(values[index])
            values[index] = matcher
            result = (prior if norm else legacy)(*values)
            counters.append(matcher.skipped)
            return result
        return identify

    normalized.identify = wrapped(True)
    scale.identify = wrapped(False)
    return counters


if __name__ == "__main__":
    counters = install()
    try:
        main()
    finally:
        print("Undefined KNN ratio tests skipped:",sum(counters),flush=True)
