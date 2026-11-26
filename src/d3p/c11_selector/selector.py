"""C11: scale selector. Decides which scale a window uses from the pose scale A and the stripe scale B (both may be missing) and the state left by the previous window.
Pure functions: the state is passed in and returned, nothing is mutated, the same input always gives the same output."""

import math

STATES = ("agree", "disagree", "only_A", "only_B", "held", "dropped")


def initial_state():
    return {"disagree": False, "scale": None, "sigma_rel": None, "held": 0}


def _eff(sigma, floor):
    return math.sqrt((0.0 if sigma is None else sigma) ** 2 + floor ** 2)


def select_scale(s_A, sigma_A, s_B, sigma_B, sel, state):
    """s_A / s_B: scale or None when the estimator is invalid; sigma_*: their relative standard errors (fit / bootstrap); sel: the 'selector' config section; state: from the previous window.
    Returns (result, new_state). result: scale (None = window not used), sigma_rel, state (one of STATES), source ('A', 'B', 'AB', 'previous' or None), disagreement (|s_B / s_A - 1| or None)."""
    ea, eb = _eff(sigma_A, sel["floor_a_rel"]), _eff(sigma_B, sel["floor_b_rel"])
    res = {"scale": None, "sigma_rel": None, "state": None, "source": None, "disagreement": None}
    new = dict(state)
    if s_A is not None and s_B is not None:
        d = abs(s_B / s_A - 1.0)
        hi, lo = sel["tau_rel"] + sel["hysteresis_rel"], sel["tau_rel"] - sel["hysteresis_rel"]
        disagree = True if d > hi else False if d < lo else bool(state["disagree"])
        res["disagreement"] = d
        new["disagree"] = disagree
        if not disagree:
            wa, wb = 1.0 / ea ** 2, 1.0 / eb ** 2
            res.update({"scale": (wa * s_A + wb * s_B) / (wa + wb), "sigma_rel": math.sqrt(1.0 / (wa + wb)), "state": "agree", "source": "AB"})
        elif sel["disagree_choice"] == "A":
            res.update({"scale": s_A, "sigma_rel": ea, "state": "disagree", "source": "A"})
        else:
            res.update({"scale": s_B, "sigma_rel": eb, "state": "disagree", "source": "B"})
    elif s_A is not None:
        res.update({"scale": s_A, "sigma_rel": ea, "state": "only_A", "source": "A"})
    elif s_B is not None:
        res.update({"scale": s_B, "sigma_rel": eb, "state": "only_B", "source": "B"})
    else:
        held = state["held"] + 1
        if state["scale"] is not None and held <= sel["max_held"]:
            res.update({"scale": state["scale"], "sigma_rel": math.sqrt(state["sigma_rel"] ** 2 + sel["held_sigma_add_rel"] ** 2), "state": "held", "source": "previous"})
        else:
            res["state"] = "dropped"
        new["held"] = held
        new["scale"], new["sigma_rel"] = res["scale"], res["sigma_rel"]
        return res, new
    new["held"] = 0
    new["scale"], new["sigma_rel"] = res["scale"], res["sigma_rel"]
    return res, new


def replay(windows, sel):
    """windows: ordered list of dicts with s_A, sigma_A, s_B, sigma_B (None for a missing scale). Returns the list of results plus a summary:
    state counts, number of agree<->disagree switches (hysteresis flicker check) and the lengths of the held runs."""
    state, out = initial_state(), []
    for w in windows:
        r, state = select_scale(w.get("s_A"), w.get("sigma_A"), w.get("s_B"), w.get("sigma_B"), sel, state)
        out.append(r)
    counts = {s: sum(r["state"] == s for r in out) for s in STATES}
    both = [r["state"] == "disagree" for r in out if r["disagreement"] is not None]
    switches = sum(a != b for a, b in zip(both[:-1], both[1:]))
    runs, cur = [], 0
    for r in out:
        if r["state"] in ("held", "dropped"):
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    return out, {"counts": counts, "switches": switches, "held_run_lengths": runs}
