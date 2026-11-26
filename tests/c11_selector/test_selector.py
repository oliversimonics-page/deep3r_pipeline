import math

import pytest

from d3p.c11_selector import initial_state, replay, select_scale

SEL = {"tau_rel": 0.10, "hysteresis_rel": 0.02, "floor_a_rel": 0.02, "floor_b_rel": 0.02, "disagree_choice": "A", "max_held": 2, "held_sigma_add_rel": 0.10}


def run(sA, sB, sel=SEL, state=None, sa=0.01, sb=0.01):
    return select_scale(sA, sa if sA is not None else None, sB, sb if sB is not None else None, sel, state or initial_state())


def test_agree_is_uncertainty_weighted_average():
    r, st = run(2.0, 2.1, sa=0.01, sb=0.04)
    assert r["state"] == "agree" and r["source"] == "AB"
    wa, wb = 1 / (0.01 ** 2 + 0.02 ** 2), 1 / (0.04 ** 2 + 0.02 ** 2)
    assert r["scale"] == pytest.approx((wa * 2.0 + wb * 2.1) / (wa + wb))
    assert 2.0 < r["scale"] < 2.1 and r["scale"] < 2.05                  # the better-known A pulls harder
    assert r["sigma_rel"] < math.sqrt(0.01 ** 2 + 0.02 ** 2)           # combining lowers the uncertainty


def test_equal_uncertainty_gives_plain_mean():
    r, _ = run(2.0, 2.2, sa=0.0, sb=0.0)
    assert r["scale"] == pytest.approx(2.1)


def test_only_a_only_b_and_neither():
    r, st = run(2.0, None)
    assert (r["state"], r["source"], r["scale"]) == ("only_A", "A", 2.0)
    r, st = run(None, 1.5)
    assert (r["state"], r["source"], r["scale"]) == ("only_B", "B", 1.5)
    r, st = run(None, None)
    assert (r["state"], r["scale"]) == ("dropped", None)                  # nothing to hold yet


@pytest.mark.parametrize("choice,expect", [("A", 2.0), ("B", 2.5)])
def test_disagreement_follows_the_configured_winner(choice, expect):
    r, st = run(2.0, 2.5, {**SEL, "disagree_choice": choice})
    assert r["state"] == "disagree" and r["scale"] == expect and r["disagreement"] == pytest.approx(0.25) and st["disagree"]


def test_boundaries_of_tau_with_hysteresis():
    sel = {**SEL, "tau_rel": 0.5, "hysteresis_rel": 0.25}               # binary-exact edges 0.75 / 0.25, so "exactly on the edge" is representable
    assert run(1.0, 1.75, sel)[0]["state"] == "agree"                   # fresh state: disagree only strictly above tau + h
    assert run(1.0, 1.7501, sel)[0]["state"] == "disagree"
    dis = {**initial_state(), "disagree": True}                         # state disagree: back to agree only strictly below tau - h
    assert run(1.0, 1.25, sel, state=dis)[0]["state"] == "disagree"
    assert run(1.0, 1.2499, sel, state=dis)[0]["state"] == "agree"


def test_no_flicker_inside_the_hysteresis_band():
    seq = [{"s_A": 1.0, "s_B": b, "sigma_A": 0.01, "sigma_B": 0.01} for b in (1.05, 1.13, 1.09, 1.11, 1.095, 1.105, 1.09, 1.07, 1.09)]
    out, summ = replay(seq, SEL)
    assert [r["state"] for r in out] == ["agree", "disagree", "disagree", "disagree", "disagree", "disagree", "disagree", "agree", "agree"]
    assert summ["switches"] == 2
    # without hysteresis the same values around tau flip on every crossing
    _, flick = replay(seq, {**SEL, "hysteresis_rel": 0.0})
    assert flick["switches"] > summ["switches"]


def test_held_then_dropped_and_recovery():
    seq = [{"s_A": 2.0, "sigma_A": 0.01, "s_B": None}, {}, {}, {}, {"s_A": 2.2, "sigma_A": 0.01, "s_B": None}]
    out, summ = replay(seq, SEL)
    assert [r["state"] for r in out] == ["only_A", "held", "held", "dropped", "only_A"]
    assert out[1]["scale"] == 2.0 and out[2]["scale"] == 2.0 and out[3]["scale"] is None
    assert out[2]["sigma_rel"] > out[1]["sigma_rel"] > out[0]["sigma_rel"]      # uncertainty grows with every held window
    assert out[1]["sigma_rel"] == pytest.approx(math.sqrt(out[0]["sigma_rel"] ** 2 + 0.10 ** 2))
    assert summ["held_run_lengths"] == [3] and summ["counts"]["held"] == 2 and summ["counts"]["dropped"] == 1
    assert out[4]["scale"] == 2.2                                          # a valid window resets the counter


def test_held_after_agree_uses_the_combined_scale():
    out, _ = replay([{"s_A": 2.0, "sigma_A": 0.0, "s_B": 2.2, "sigma_B": 0.0}, {}], SEL)
    assert out[1]["state"] == "held" and out[1]["scale"] == pytest.approx(out[0]["scale"])


def test_replay_is_deterministic_and_does_not_mutate_state():
    seq = [{"s_A": 2.0, "sigma_A": 0.02, "s_B": 2.3, "sigma_B": 0.01}, {"s_A": None, "s_B": 1.4, "sigma_B": 0.02}, {}]
    a = replay(seq, SEL)
    b = replay(seq, SEL)
    assert a == b
    st = initial_state()
    snap = dict(st)
    select_scale(2.0, 0.01, 2.5, 0.01, SEL, st)
    assert st == snap


def test_missing_sigma_is_treated_as_zero_fit_error():
    r, _ = select_scale(2.0, None, 2.0, None, SEL, initial_state())
    assert r["sigma_rel"] == pytest.approx(0.02 / math.sqrt(2))


def test_config_section_is_valid():
    from pathlib import Path
    from d3p.common.config import load_config
    cfg = load_config(Path(__file__).resolve().parents[2] / "configs" / "pipeline.yaml")
    assert cfg["selector"]["disagree_choice"] in ("A", "B") and cfg["selector"]["hysteresis_rel"] < cfg["selector"]["tau_rel"]
