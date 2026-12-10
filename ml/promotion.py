"""Decision rules for continuous training: when to retrain, when to promote.

Primary metric: macro-F1 on the held-out evaluation set. HIGHER IS BETTER.

Retraining rule (should_retrain). Retrain when any of these holds:
  1. there is no champion yet (first release),
  2. the selected dataset version is not the one the champion was trained on
     (a new validated data delivery),
  3. the champion's macro-F1 on the held-out set is below the quality floor
     (performance dropped).

Promotion rule (decide). A candidate is promoted only if:
  1. its macro-F1 reaches the quality floor, and
  2. it beats the current champion by at least `min_improvement`
     (this second check is skipped when there is no champion).

The gates are fixed here, before any evaluation, so a result cannot move them.
"""
import math
from dataclasses import dataclass

PRIMARY_METRIC = "macro_f1"
HIGHER_IS_BETTER = True

_EPSILON = 1e-9  # absorbs float rounding when a score sits exactly on a threshold


@dataclass(frozen=True)
class Gates:
    floor: float = 0.70  # minimum acceptable macro-F1 for any model in production
    min_improvement: float = 0.01  # a candidate must beat the champion by >= 1 point


DEFAULT_GATES = Gates()


@dataclass(frozen=True)
class PromotionDecision:
    promote: bool
    reason: str


@dataclass(frozen=True)
class RetrainDecision:
    retrain: bool
    reason: str


def _check_score(name: str, score: float) -> None:
    if score is None or not math.isfinite(score):
        raise ValueError(f"{name} must be a finite number, got {score!r}")


def decide(
    champion_score: float | None, candidate_score: float, gates: Gates = DEFAULT_GATES
) -> PromotionDecision:
    """Decide whether the candidate replaces the champion (None = no champion yet)."""
    _check_score("candidate_score", candidate_score)
    if champion_score is not None:
        _check_score("champion_score", champion_score)

    if candidate_score < gates.floor - _EPSILON:
        return PromotionDecision(
            False,
            f"rejected: candidate {PRIMARY_METRIC} {candidate_score:.4f} is below "
            f"the quality floor {gates.floor:.4f}",
        )
    if champion_score is None:
        return PromotionDecision(
            True,
            f"promoted: no champion yet and candidate {candidate_score:.4f} "
            f"reaches the floor {gates.floor:.4f}",
        )

    improvement = candidate_score - champion_score
    if improvement < gates.min_improvement - _EPSILON:
        return PromotionDecision(
            False,
            f"rejected: improvement {improvement:+.4f} over champion "
            f"{champion_score:.4f} is below the required {gates.min_improvement:.4f}",
        )
    return PromotionDecision(
        True,
        f"promoted: candidate {candidate_score:.4f} beats champion "
        f"{champion_score:.4f} by {improvement:+.4f} "
        f"(required {gates.min_improvement:.4f})",
    )


def should_retrain(
    champion_dataset_version: str | None,
    selected_dataset_version: str,
    champion_score: float | None,
    gates: Gates = DEFAULT_GATES,
) -> RetrainDecision:
    """Decide whether a candidate should be trained for the selected dataset version.

    `champion_dataset_version` and `champion_score` are None when there is no champion.
    """
    if champion_dataset_version is None:
        return RetrainDecision(True, "retrain: no champion yet (first release)")
    if champion_score is None:
        raise ValueError("champion_score is required when a champion exists")
    _check_score("champion_score", champion_score)

    if champion_dataset_version != selected_dataset_version:
        return RetrainDecision(
            True,
            f"retrain: new dataset version {selected_dataset_version} "
            f"(champion was trained on {champion_dataset_version})",
        )
    if champion_score < gates.floor - _EPSILON:
        return RetrainDecision(
            True,
            f"retrain: champion {PRIMARY_METRIC} {champion_score:.4f} dropped "
            f"below the floor {gates.floor:.4f}",
        )
    return RetrainDecision(
        False,
        f"skip: champion already trained on {selected_dataset_version} "
        f"and still above the floor ({champion_score:.4f})",
    )
