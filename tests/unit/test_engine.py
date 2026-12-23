"""Gate A: engine correctness. Every expected value is written by hand or comes from
tests/fixtures/oracle.py, which shares no code with the engine."""
import random
from collections import Counter
import pytest

from src.phase3_des.engine import Calendar, DeadlockError, EngineError, execute
from src.phase3_des.model import (Net, Node, Transition, UnsoundNet, check_soundness,
                                  enabled, graph, net_from_graph)
from tests.fixtures.oracle import longest_path


def dag(**parents):
    return net_from_graph(graph([Node(k, k, frozenset(v.split())) for k, v in parents.items()]))


def lags(**d):
    return lambda p, t, c: (d[t.name], "fixed")


def times(tr):
    return {e.name: e.event_time for e in tr.events}


def test_calendar_orders_by_time_priority_sequence():
    c = Calendar()
    c.push(2, 0, "late"); c.push(1, 5, "low"); c.push(1, 0, "first"); c.push(1, 0, "second")
    assert [c.pop()[2] for _ in range(4)] == ["first", "second", "low", "late"]


def test_calendar_cancel():
    c = Calendar()
    i = c.push(1, 0, "x"); c.push(2, 0, "y"); c.cancel(i)
    assert len(c) == 1 and c.pop()[2] == "y" and c.pop() is None


def test_sequence():
    assert times(execute(dag(a="", b="a", c="b"), 1, lags(a=1, b=2, c=3), start=0)) == {"a": 1, "b": 3, "c": 6}


def test_parallel_branches_take_the_maximum_not_the_sum():
    tr = execute(dag(s="", a="s", b="s", j="a b"), 1, lags(s=0, a=1, b=2, j=0), start=0)
    assert times(tr)["j"] == 2


def test_parallel_activities_overlap():
    tr = execute(dag(s="", a="s", b="s"), 1, lags(s=0, a=1, b=2), start=0)
    e = {x.name: x for x in tr.events}
    assert min(e["a"].event_time, e["b"].event_time) - max(e["a"].enabled_at, e["b"].enabled_at) == 1


def test_and_join_waits_for_the_later_branch_whichever_it_is():
    n = dag(s="", a="s", b="s", j="a b")
    assert times(execute(n, 1, lags(s=0, a=5, b=2, j=1), start=0))["j"] == 6
    assert times(execute(n, 1, lags(s=0, a=2, b=7, j=1), start=0))["j"] == 8


def test_marking_and_enabling_step_by_step():
    n = dag(s="", a="s", b="s", j="a b")
    assert [t.name for t in enabled(n, n.initial, None)] == ["s"]
    assert [t.name for t in enabled(n, Counter({"s->a": 1, "s->b": 1}), None)] == ["a", "b"]
    assert enabled(n, Counter({"a->j": 1}), None) == []
    assert [t.name for t in enabled(n, Counter({"a->j": 1, "b->j": 1}), None)] == ["j"]


def test_shared_downstream_activity_moves_with_the_critical_branch_only():
    n = dag(s="", a="s", b="s", j="a b")
    assert times(execute(n, 1, lags(s=0, a=3, b=9, j=1), start=0))["j"] == 10
    assert times(execute(n, 1, lags(s=0, a=1, b=9, j=1), start=0))["j"] == 10
    assert times(execute(n, 1, lags(s=0, a=3, b=4, j=1), start=0))["j"] == 5


def test_hidden_common_event_moves_both_children():
    g = graph([Node("s", "s", frozenset()), Node("h", None, frozenset({"s"})),
               Node("a", "a", frozenset({"h"})), Node("b", "b", frozenset({"h"}))])
    n = net_from_graph(g)
    for h in (4, 9):
        tr = execute(n, 1, lags(s=0, h=h, a=1, b=2), start=0)
        assert times(tr) == {"s": 0, "h": h, "a": h + 1, "b": h + 2}
        assert [e.name for e in tr.visible()] == ["s", "a", "b"]


def xor(guard_a, guard_b):
    n = Net("xor", initial=Counter(p0=1), final=Counter(end=1))
    n.add(Transition("a", "a", ("p0",), ("end",), guard_a))
    n.add(Transition("b", "b", ("p0",), ("end",), guard_b))
    return n


def test_conditional_route_and_missing_attribute():
    n = xor(lambda p: p["flag"] is True, lambda p: p["flag"] is False)
    run = lambda f: [e.name for e in execute(n, {"flag": f}, lags(a=1, b=1), start=0).events]
    assert run(True) == ["a"] and run(False) == ["b"]
    with pytest.raises(DeadlockError):     # missing is neither true nor false
        run(None)


def test_choice_takes_exactly_one_route_when_both_guards_hold():
    n = xor(None, None)
    assert [e.name for e in execute(n, 1, lags(a=1, b=0), start=0).events] == ["a"]


def test_deadlock_is_reported_with_patient_time_and_marking():
    n = Net("d", initial=Counter(p=1), final=Counter(end=1))
    n.add(Transition("a", "a", ("p",), ("q",)))
    n.add(Transition("j", "j", ("q", "never"), ("end",)))
    with pytest.raises(DeadlockError) as e:
        execute(n, "P7", lags(a=2, j=1), start=0)
    assert "P7" in str(e.value) and "time=2" in str(e.value) and "'q': 1" in str(e.value)


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf")])
def test_invalid_lag_is_refused(bad):
    with pytest.raises(EngineError):
        execute(dag(a=""), 1, lags(a=bad), start=0)


def test_ties_resolve_the_same_way_every_time():
    n = dag(s="", x="s", y="s", z="s")
    runs = {tuple(e.name for e in execute(n, 1, lags(s=0, x=1, y=1, z=1), start=0).events) for _ in range(50)}
    assert runs == {("s", "x", "y", "z")}


def test_loop_net_with_a_counter_guard_terminates():
    """Repeats inside the net: redo twice, then leave."""
    n = Net("loop", initial=Counter(p=1), final=Counter(end=1))
    state = {"k": 0}
    n.add(Transition("do", "do", ("p",), ("q",)))
    n.add(Transition("again", None, ("q",), ("p",), lambda _: state["k"] < 3))
    n.add(Transition("leave", None, ("q",), ("end",), lambda _: state["k"] >= 3))

    def mon(tr, m, c):
        state["k"] = tr.count("do")
    tr = execute(n, 1, lambda p, t, c: (1 if t.activity else 0, "x"), start=0, monitors=[mon])
    assert tr.count("do") == 3 and tr.events[-1].event_time == 3


def random_dag(rng, n):
    parents = {}
    for i in range(n):
        k = 0 if i == 0 else rng.randint(1, min(i, 4))
        parents[f"n{i}"] = {f"n{j}" for j in rng.sample(range(i), k)}
    return parents


def test_engine_equals_independent_longest_path_on_1000_random_networks():
    rng, worst = random.Random(7), 0.0
    for _ in range(1000):
        par = random_dag(rng, rng.randint(2, 25))
        lag = {k: rng.choice([0.0, rng.expovariate(1.0)]) for k in par}
        net = net_from_graph(graph([Node(k, k, frozenset(v)) for k, v in par.items()]))
        tr = execute(net, 0, lambda p, t, c: (lag[t.name], "x"), start=0)
        exp = longest_path(par, lag, {"n0": lag["n0"]})
        got = times(tr)
        assert got.keys() == exp.keys()
        worst = max(worst, max(abs(got[k] - exp[k]) for k in exp))
        seq = [e.event_time for e in tr.events]
        assert seq == sorted(seq)                                   # clock never goes back
        for e in tr.events:
            assert all(got[q] <= e.enabled_at + 1e-12 for q in par[e.name])
    assert worst <= 1e-9


def test_removing_an_arc_changes_execution_only_if_the_arc_was_binding():
    with_arc, without = dag(s="", a="s", b="s a"), dag(s="", a="s", b="s")
    f = lags(s=0, a=5, b=1)
    assert times(execute(with_arc, 1, f, start=0))["b"] == 6
    assert times(execute(without, 1, f, start=0))["b"] == 1


def test_a_change_can_make_an_event_later():
    n = dag(s="", a="s", b="a")
    assert times(execute(n, 1, lags(s=0, a=9, b=1), start=0))["b"] > times(execute(n, 1, lags(s=0, a=2, b=1), start=0))["b"]


# --- soundness ---------------------------------------------------------------
def test_generated_nets_are_sound():
    rng = random.Random(3)
    for _ in range(60):
        par = random_dag(rng, rng.randint(2, 8))
        check_soundness(net_from_graph(graph([Node(k, k, frozenset(v)) for k, v in par.items()])))


def test_soundness_rejects_dead_deadlocking_and_improper_nets():
    dead = Net("dead", initial=Counter(p=1), final=Counter(end=1))
    dead.add(Transition("a", "a", ("p",), ("end",))); dead.add(Transition("z", "z", ("never",), ("end",)))
    lock = Net("lock", initial=Counter(p=1), final=Counter(end=1))
    lock.add(Transition("a", "a", ("p",), ("end",))); lock.add(Transition("b", "b", ("p",), ("trap",)))
    imp = Net("improper", initial=Counter(p=1), final=Counter(end=1))
    imp.add(Transition("a", "a", ("p",), ("end", "left")))
    for n in (dead, lock, imp):
        with pytest.raises(UnsoundNet):
            check_soundness(n)
