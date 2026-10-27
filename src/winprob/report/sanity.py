from winprob.report.schema import Report

END_AGREEMENT_FLOOR = 0.80
"""Corpus games range from 87% to 100%; a flipped attacker frame lands near 2%."""


def end_agreement(report: Report) -> float:
    """Share of rounds whose curve ends on the side of the team that won."""
    hits = [(r.curve[-1].p > 0.5) == r.attackers_won for r in report.rounds]
    return sum(hits) / len(hits)
