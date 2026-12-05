"""All optimal monotone1:1 assignments;ambiguity is not resolved with arbitrary tie-breaking."""


def monotone_alignment(candidates, maximum_states=100000):
    candidates = [sorted(set(options)) for options in candidates]
    if any(not isinstance(j, int) or j < 0 for row in candidates for j in row):
        raise ValueError("Nonnegative integer scan indices required")
    levels = [{-1: (0, 1)}]
    parents = []
    for options in candidates:
        current = {}
        links = {}
        for last, (score, count) in levels[-1].items():
            for choice in [None, *[j for j in options if j > last]]:
                nxt = last if choice is None else choice
                value = score + (choice is not None)
                old = current.get(nxt, (-1, 0))
                if value > old[0]:
                    current[nxt] = (value, count)
                    links[nxt] = {(last, choice)}
                elif value == old[0]:
                    current[nxt] = (value, min(2, old[1] + count))
                    links[nxt].add((last, choice))
        levels.append(current)
        parents.append(links)
        if sum(len(level) for level in levels) > maximum_states:
            raise ValueError("Alignment state budget exceeded;do not silently truncate candidates")
    best = max(score for score, _ in levels[-1].values())
    active = {last for last, (score, _) in levels[-1].items() if score == best}
    ways = min(2, sum(levels[-1][last][1] for last in active))
    supports = [set() for _ in candidates]
    for index in range(len(candidates) - 1, -1, -1):
        previous = set()
        for last in active:
            for prev, choice in parents[index][last]:
                supports[index].add(choice)
                previous.add(prev)
        active = previous
    rows = []
    for index, options in enumerate(supports):
        status = (
            "UNMATCHED" if options == {None} else "UNIQUE" if len(options) == 1 else "AMBIGUOUS"
        )
        rows.append(
            {
                "original_index": index,
                "status": status,
                "reconstructed_index": next(iter(options)) if status == "UNIQUE" else None,
                "supported_indices": sorted(j for j in options if j is not None),
                "unmatched_is_possible": None in options,
            }
        )
    return {
        "maximum_matches": best,
        "optimal_assignments_capped_at_two": ways,
        "globally_unique": ways == 1,
        "rows": rows,
    }
