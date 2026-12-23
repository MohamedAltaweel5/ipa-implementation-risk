"""S2 on synthetic data only: lactate informs the route instead of gating every patient.
Shows run-time routing, a guard that reads an earlier result, a timer and cancellation.
This is a capability test. No recorded patient is routed this way."""
from collections import Counter
import pytest
from src.phase3_des.engine import Calendar, DeadlockError, execute
from src.phase3_des.model import Net, Transition, check_soundness

LAG = {"triage": 10, "abx_now": 5, "lactate": 20, "assess": 60, "abx_after_lactate": 5, "abx_after_assessment": 5}


def net():
    n = Net("S2", initial=Counter(p=1), final=Counter(end=1)); T = Transition
    n.add(T("triage", "S", ("p",), ("q",)))
    n.add(T("abx_now", "A", ("q",), ("end",), lambda x: x["likely"] is True))
    n.add(T("lactate", "L", ("q",), ("r",), lambda x: x["likely"] is not True))      # missing: assessed, not assumed
    n.add(T("abx_after_lactate", "A", ("r",), ("end",), lambda x: x["lactate"] > 2))
    n.add(T("assess", None, ("r",), ("s",), lambda x: x["lactate"] <= 2))
    n.add(T("abx_after_assessment", "A", ("s",), ("end",)))
    return n


@pytest.mark.parametrize("likely,lactate,route,t", [
    (True, 9, ["S", "A"], 15), (False, 3, ["S", "L", "A"], 35), (False, 1, ["S", "L", "A"], 95), (None, 1, ["S", "L", "A"], 95)])
def test_route_and_time_by_hand(likely, lactate, route, t):
    tr = execute(net(), {"likely": likely, "lactate": lactate}, lambda p, x, c: (LAG[x.name], "x"), start=0)
    assert [e.activity for e in tr.visible()] == route and tr.first("A") == t


def test_net_is_sound():
    check_soundness(net())


def test_timer_is_cancelled_when_the_event_comes_first():
    c = Calendar(); timer = c.push(60, 0, "deadline"); c.push(35, 0, "abx")
    assert c.pop()[2] == "abx"
    c.cancel(timer)
    assert c.pop() is None
