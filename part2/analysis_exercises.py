"""Two guided comparisons on paired evaluation records."""


def math_by_level(questions):
    """Group math questions by difficulty.

    Each question has a level and correct_draws for original, teacher, sft and opd.
    Return a dict keyed by the levels present. Each value contains questions,
    pass_at_1 (a dict of fractions for all four arms), sft_wins, opd_wins and ties.
    Count a question in sft_wins or opd_wins when that method has more correct draws.
    """
    arms = ("original", "teacher", "sft", "opd")
    stats = {}
    for question in questions:
        level = question["level"]
        if level not in stats:
            stats[level] = {
                "questions": 0,
                "pass_at_1": {arm: 0 for arm in arms},
                "sft_wins": 0,
                "opd_wins": 0,
                "ties": 0,
            }
        group = stats[level]
        correct = question["correct_draws"]
        group["questions"] += 1
        for arm in arms:
            group["pass_at_1"][arm] += correct[arm]
        if correct["sft"] > correct["opd"]:
            group["sft_wins"] += 1
        elif correct["opd"] > correct["sft"]:
            group["opd_wins"] += 1
        else:
            group["ties"] += 1

    for group in stats.values():
        for arm in arms:
            group["pass_at_1"][arm] /= 4 * group["questions"]
    return stats


def ifeval_transitions(questions):
    """Compare each adapter with the original student at the pass@4 threshold.

    Return a dict keyed by sft and opd. For each adapter, count retained
    (pass to pass), lost (pass to fail), gained (fail to pass) and
    still_failing (fail to fail). A question passes if at least one draw succeeds.
    """
    stats = {
        arm: {"retained": 0, "lost": 0, "gained": 0, "still_failing": 0}
        for arm in ("sft", "opd")
    }
    for question in questions:
        correct = question["correct_draws"]
        original_passed = correct["original"] > 0
        for arm in stats:
            adapter_passed = correct[arm] > 0
            if original_passed:
                category = "retained" if adapter_passed else "lost"
            else:
                category = "gained" if adapter_passed else "still_failing"
            stats[arm][category] += 1
    return stats
