from winprob.errors import EngineError
from winprob.report.schema import Report

END_AGREEMENT_FLOOR = 0.80
"""Corpus games range from 87% to 100%; a flipped attacker frame lands near 2%."""


class ImplausibleReport(EngineError):
    """A report whose curves end on the loser's side in most rounds is a bug."""


def end_agreement(report: Report) -> float:
    """Share of rounds whose curve ends on the side of the team that won."""
    hits = [(r.curve[-1].p > 0.5) == r.attackers_won for r in report.rounds]
    return sum(hits) / len(hits)


def check_end_agreement(report: Report) -> float:
    agreement = end_agreement(report)
    if agreement < END_AGREEMENT_FLOOR:
        raise ImplausibleReport(
            f"Curves end on the winner's side in {agreement:.0%} of rounds, "
            f"below the {END_AGREEMENT_FLOOR:.0%} floor."
        )
    return agreement
