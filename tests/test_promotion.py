"""Promotion and retraining rules: candidates that pass and fail, plus edge cases."""
import math

import pytest

from ml.promotion import Gates, decide, should_retrain

GATES = Gates(floor=0.70, min_improvement=0.01)


# --- decide(): candidates that should be promoted -------------------------------------

def test_candidate_clearly_better_is_promoted():
    decision = decide(champion_score=0.78, candidate_score=0.89, gates=GATES)
    assert decision.promote is True
    assert "promoted" in decision.reason


def test_candidate_exactly_at_min_improvement_is_promoted():
    assert decide(0.80, 0.81, GATES).promote is True


def test_first_release_promotes_when_above_floor():
    decision = decide(champion_score=None, candidate_score=0.77, gates=GATES)
    assert decision.promote is True
    assert "no champion" in decision.reason


def test_candidate_exactly_at_floor_is_promoted_on_first_release():
    assert decide(None, 0.70, GATES).promote is True


# --- decide(): candidates that should be rejected -------------------------------------

def test_candidate_worse_than_champion_is_rejected():
    decision = decide(0.89, 0.80, GATES)
    assert decision.promote is False
    assert "improvement" in decision.reason


def test_candidate_equal_to_champion_is_rejected():
    assert decide(0.85, 0.85, GATES).promote is False


def test_improvement_just_below_threshold_is_rejected():
    assert decide(0.80, 0.8095, GATES).promote is False


def test_candidate_below_floor_is_rejected_even_without_champion():
    decision = decide(None, 0.60, GATES)
    assert decision.promote is False
    assert "floor" in decision.reason


def test_candidate_below_floor_is_rejected_even_if_it_beats_champion():
    # champion is bad (0.50), candidate improves a lot but is still under the floor
    decision = decide(0.50, 0.65, GATES)
    assert decision.promote is False
    assert "floor" in decision.reason


# --- decide(): invalid input ----------------------------------------------------------

@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, None])
def test_non_finite_candidate_score_raises(bad):
    with pytest.raises(ValueError):
        decide(0.8, bad, GATES)


def test_nan_champion_score_raises():
    with pytest.raises(ValueError):
        decide(math.nan, 0.9, GATES)


# --- should_retrain() -----------------------------------------------------------------

def test_retrain_when_no_champion():
    assert should_retrain(None, "v1", None, GATES).retrain is True


def test_retrain_on_new_dataset_version():
    decision = should_retrain("v1", "v2", 0.78, GATES)
    assert decision.retrain is True
    assert "v2" in decision.reason


def test_retrain_when_champion_dropped_below_floor():
    decision = should_retrain("v2", "v2", 0.65, GATES)
    assert decision.retrain is True
    assert "floor" in decision.reason


def test_no_retrain_when_same_data_and_champion_healthy():
    assert should_retrain("v2", "v2", 0.89, GATES).retrain is False


def test_champion_without_score_raises():
    with pytest.raises(ValueError):
        should_retrain("v1", "v2", None, GATES)
