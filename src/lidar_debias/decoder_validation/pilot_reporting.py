"""Non-vacuous pilot decisions;software success is distinct from scientific outcome."""


def scientific_outcome(summary):
    if summary.get("execution_status") != "EXECUTED":
        return "BLOCKED"
    if (
        summary.get("selected_takes", 0) < 4
        or summary.get("represented_classes", 0) < 4
        or summary.get("evaluable_interior_frames", 0) <= 0
        or summary.get("takes_with_evaluable_frames", 0) != summary["selected_takes"]
    ):
        return "FAIL"
    n = summary["evaluable_interior_frames"]
    matched = summary.get("exact_or_multiset_evaluable_frames", 0)
    if matched == 0:
        return "FAIL"
    if (
        matched != n
        or not summary.get("all_selected_successfully_decoded")
        or not summary.get("temporal_correspondence_unambiguous")
        or not summary.get("new_point_provenance_traceable")
        or not summary.get("original_row_ownership_identifiable")
    ):
        return "PARTIAL_PASS"
    return "PASS_FOR_EXPANSION"


def matching_rates(matched_interior, evaluable, matched_all, original_frames):
    if any(x < 0 for x in (matched_interior, evaluable, matched_all, original_frames)):
        raise ValueError("Nonnegative counts required")
    if matched_interior > evaluable or matched_all > original_frames:
        raise ValueError("Invalid match accounting")
    return {
        "conditional_interior_match_rate": matched_interior / evaluable if evaluable else None,
        "unconditional_matching_coverage": matched_all / original_frames
        if original_frames
        else None,
    }
