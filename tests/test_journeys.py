"""Journeys that respect time, checked against a brute-force oracle.

The oracle searches `(node, arrival)` states breadth first, over every way each edge can be
crossed (a presence span at each moment it's present), so it knows the fewest hops to each
state. Journeys are checked over events, transit spans and presence spans, with node lifetimes
or without, for `earliest_arrival()`, `latest_departure()` and each objective of `path()`.
"""

import datetime as dt
import warnings

import edgecase as ec
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

# --- The oracle ------------------------------------------------------------------------------


def crossings(rows, directed, presence):
    """(edge, tail, head, departure, arrival) for each way each edge can be crossed, and for a
    presence span, at each moment it's present."""
    out = []
    for eid, u, v, s, e in rows:
        moments = [(t, t) for t in range(s, e)] if presence and e != s else [(s, e)]
        for dep, arr in moments:
            out.append((eid, u, v, dep, arr))
            if not directed and u != v:
                out.append((eid, v, u, dep, arr))
    return out


def alive(life, node, t):
    born, died = life.get(node, (None, None))
    return (born is None or t >= born) and (died is None or t < died)


def can_take(hop, at, opts, strict, life):
    """Whether a journey can cross `hop` after arriving at its tail at `at` (`None` when the
    journey starts with it)."""
    _, u, v, dep, arr = hop
    if opts["deadline"] is not None and arr > opts["deadline"]:
        return False
    if opts["start"] is not None and dep < opts["start"]:
        return False
    if not (alive(life, u, dep) and alive(life, v, arr)):
        return False
    if at is None:
        return True
    if dep < at or (strict and dep == at):
        return False
    wait = dep - at
    least, most = opts["min_wait"], opts["max_wait"]
    return (least is None or wait >= least) and (most is None or wait <= most)


def layers(hops, roots, opts, strict, life):
    """Each `(node, arrival)` state that journeys from `roots` (`(node, arrival)` pairs, with
    `None` for a journey's start) reach: the fewest hops to it, and the least last edge among
    the journeys with that many."""
    found = {}
    frontier = list(roots)
    n = 0
    while frontier:
        n += 1
        reached = {}
        for node, at in frontier:
            for hop in hops:
                if hop[1] != node or not can_take(hop, at, opts, strict, life):
                    continue
                state = (hop[2], hop[4])
                if state not in found:
                    reached[state] = min(reached.get(state, hop[0]), hop[0])
        for state, eid in reached.items():
            found[state] = (n, eid)
        frontier = list(reached)
    return found


def earliest(hops, source, opts, strict, life):
    """Each node's (arrival, hops, last edge), minimized in that order over every journey."""
    best = {}
    for (v, a), (n, eid) in layers(hops, [(source, None)], opts, strict, life).items():
        if v != source and (v not in best or (a, n, eid) < best[v]):
            best[v] = (a, n, eid)
    return best


def onward(hops, hop, target, opts, strict, life):
    """The arrivals at `target`, with the fewest hops to each, of journeys that start with
    `hop` (taken at the start of the journey)."""
    if hop[2] == target:
        return {hop[4]: 1}
    found = layers(hops, [(hop[2], hop[4])], opts, strict, life)
    return {a: n + 1 for (v, a), (n, _) in found.items() if v == target}


def latest(hops, target, opts, strict, life):
    """Each node's (departure, hops, first edge): the latest departure, then the fewest hops
    and the least first edge, over every journey to `target`."""
    best = {}
    for hop in hops:
        u = hop[1]
        if u == target or not can_take(hop, None, opts, strict, life):
            continue
        arrivals = onward(hops, hop, target, opts, strict, life)
        if arrivals:
            key = (-hop[3], min(arrivals.values()), hop[0])
            if u not in best or key < best[u]:
                best[u] = key
    return {u: (-d, n, eid) for u, (d, n, eid) in best.items()}


def fewest(hops, source, target, opts, strict, life):
    """The (hops, arrival) of the journey to `target` with the fewest hops, arriving earliest."""
    found = layers(hops, [(source, None)], opts, strict, life)
    reached = [(n, a) for (v, a), (n, _) in found.items() if v == target]
    return min(reached, default=None)


def fastest(hops, source, target, opts, strict, life):
    """The (time taken, arrival) of the quickest journey to `target`, arriving earliest."""
    best = None
    for hop in hops:
        if hop[1] != source or not can_take(hop, None, opts, strict, life):
            continue
        for a in onward(hops, hop, target, opts, strict, life):
            if best is None or (a - hop[3], a) < best:
                best = (a - hop[3], a)
    return best


def check_journey(path, hops, source, target, opts, strict, life):
    """The path is a journey from `source` to `target` within the options."""
    at, node = None, source
    for hop in path.rows():
        assert hop in hops
        assert hop[1] == node
        assert can_take(hop, at, opts, strict, life)
        at, node = hop[4], hop[2]
    assert node == target


# --- The cases -------------------------------------------------------------------------------


@st.composite
def cases(draw):
    n = draw(st.integers(2, 5))
    m = draw(st.integers(1, 7))
    pairs = st.tuples(st.integers(0, n - 1), st.integers(0, n - 1))
    edges = draw(st.lists(pairs, min_size=m, max_size=m))
    starts = draw(st.lists(st.integers(0, 6), min_size=m, max_size=m))
    span = draw(st.sampled_from(["event", "transit", "presence"]))
    lengths = None
    if span != "event":
        lengths = draw(st.lists(st.integers(0, 3), min_size=m, max_size=m))
    born = died = None
    if draw(st.booleans()):
        born = draw(st.lists(st.none() | st.integers(0, 4), min_size=n, max_size=n))
        died = [
            None if b is None or not draw(st.booleans()) else b + draw(st.integers(1, 6))
            for b in born
        ]
    nodes = st.integers(0, n - 1)
    opts = {
        "directed": draw(st.booleans()),
        "strict": draw(st.sampled_from([None, True, False])),
        "min_wait": draw(st.sampled_from([None, 0, 1, 2])),
        "max_wait": draw(st.sampled_from([None, None, 0, 1, 3])),
        "start": draw(st.sampled_from([None, 0, 2])),
        "deadline": draw(st.sampled_from([None, 4, 8])),
        "respect_nodes": draw(st.booleans()),
        "source": f"n{draw(nodes)}",
        "target": f"n{draw(nodes)}",
    }
    if opts["min_wait"] is not None and opts["max_wait"] is not None:
        opts["max_wait"] = max(opts["max_wait"], opts["min_wait"])
    return n, edges, starts, span, lengths, born, died, opts


def build(case):
    """The graph, the oracle's crossings and lifetimes, and the strictness journeys have."""
    n, edges, starts, span, lengths, born, died, opts = case
    nodes = {"id": [f"n{i}" for i in range(n)]}
    if born is not None:
        nodes.update(born=born, died=died)
    columns = {
        "source": [f"n{a}" for a, _ in edges],
        "target": [f"n{b}" for _, b in edges],
        "t": starts,
    }
    options = {}
    if lengths is not None:
        columns["end"] = [s + d for s, d in zip(starts, lengths)]
        options.update(end="end", span="transit" if span == "transit" else "presence")
    if born is not None:
        options.update(node_time="born", node_end="died")
    g = ec.Graph(
        nodes_df=pl.DataFrame(nodes, schema_overrides={"born": pl.Int64, "died": pl.Int64}),
        edges_df=pl.DataFrame(columns),
        directed=opts["directed"],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g.set_time("t", **options)
    df = g.get_edge_df()
    ends = df["end"] if lengths is not None else df["t"]
    rows = list(zip(df["id"], df["source"], df["target"], df["t"], ends))
    # presence spans of no length are events, so journeys can do all they can with events
    presence = span == "presence" and any(lengths)
    hops = crossings(rows, opts["directed"], presence)
    life = {}
    if born is not None and opts["respect_nodes"]:
        life = {g.get_id_from_label(f"n{i}"): (born[i], died[i]) for i in range(n)}
    strict = opts["strict"] if opts["strict"] is not None else span == "event"
    return g, hops, life, strict, presence


def options(opts):
    names = ("start", "deadline", "strict", "min_wait", "max_wait", "respect_nodes")
    return {k: opts[k] for k in names}


@settings(max_examples=400, deadline=None)
@given(cases())
def test_earliest_arrival_matches_the_oracle(case):
    g, hops, life, strict, presence = build(case)
    opts = case[-1]
    kwargs = options(opts)
    source = g.get_id_from_label(opts["source"])
    frame = g.time.earliest_arrival(opts["source"], **kwargs)
    got = {r["id"]: (r["arrival"], r["hops"], r["via"]) for r in frame.iter_rows(named=True)}
    assert next(iter(got)) == source
    assert got.pop(source) == (opts["start"], 0, None)
    arrivals = [a for a, _, _ in got.values()]
    assert arrivals == sorted(arrivals)
    expected = earliest(hops, source, opts, strict, life)
    assert {v: a for v, (a, _, _) in got.items()} == {v: a for v, (a, _, _) in expected.items()}
    if opts["max_wait"] is not None:
        # the fewest hops among the earliest journeys, then the least last edge
        assert got == expected
    else:
        # the via edges form a tree: each node's hops and via follow from its tail's
        arrival = {v: a for v, (a, _, _) in got.items()}
        n_hops = {v: h for v, (_, h, _) in got.items()}
        arrival[source], n_hops[source] = None, 0
        for v, (a, h, via) in got.items():
            candidates = [
                (n_hops[hop[1]] + 1, hop[0])
                for hop in hops
                if hop[2] == v
                and hop[1] != v
                and hop[1] in arrival
                and hop[4] == a
                and can_take(hop, arrival[hop[1]], opts, strict, life)
            ]
            assert (h, via) == min(candidates)
    for v, (a, h, via) in got.items():
        path = g.time.path(opts["source"], v, **kwargs)
        assert path.height == h
        assert path["arrival"].to_list()[-1] == a
        assert path["edge"].to_list()[-1] == via
        check_journey(path, hops, source, v, opts, strict, life)


@settings(max_examples=300, deadline=None)
@given(cases())
def test_latest_departure_matches_the_oracle(case):
    g, hops, life, strict, presence = build(case)
    opts = case[-1]
    kwargs = options(opts)
    target = g.get_id_from_label(opts["target"])
    frame = g.time.latest_departure(opts["target"], **kwargs)
    assert frame.columns == ["id", "label", "departure", "hops", "via"]
    got = {r["id"]: (r["departure"], r["hops"], r["via"]) for r in frame.iter_rows(named=True)}
    assert next(iter(got)) == target
    assert got.pop(target) == (opts["deadline"], 0, None)
    departures = [d for d, _, _ in got.values()]
    assert departures == sorted(departures, reverse=True)
    expected = latest(hops, target, opts, strict, life)
    assert {u: d for u, (d, _, _) in got.items()} == {u: d for u, (d, _, _) in expected.items()}
    if opts["max_wait"] is not None:
        assert got == expected
    for u, (d, h, via) in got.items():
        path = g.time.path(u, opts["target"], objective="latest", **kwargs)
        assert path.height == h
        assert path["departure"].to_list()[0] == d
        assert path["edge"].to_list()[0] == via
        check_journey(path, hops, u, target, opts, strict, life)


@settings(max_examples=400, deadline=None)
@given(cases())
def test_path_objectives_match_the_oracle(case):
    g, hops, life, strict, presence = build(case)
    opts = case[-1]
    kwargs = options(opts)
    source = g.get_id_from_label(opts["source"])
    target = g.get_id_from_label(opts["target"])

    def path(objective):
        found = g.time.path(opts["source"], opts["target"], objective=objective, **kwargs)
        if source == target:
            assert found.height == 0
        elif found.height:
            check_journey(found, hops, source, target, opts, strict, life)
        return found

    if source == target:
        for objective in ("earliest", "latest", "fewest_hops"):
            path(objective)
        return
    found = path("earliest")
    expected = earliest(hops, source, opts, strict, life).get(target)
    assert found["arrival"].to_list()[-1:] == ([expected[0]] if expected else [])

    found = path("latest")
    expected = latest(hops, target, opts, strict, life).get(source)
    assert found["departure"].to_list()[:1] == ([expected[0]] if expected else [])

    found = path("fewest_hops")
    expected = fewest(hops, source, target, opts, strict, life)
    if expected is None:
        assert found.height == 0
    else:
        assert (found.height, found["arrival"].to_list()[-1]) == expected

    found = path("fastest")
    expected = fastest(hops, source, target, opts, strict, life)
    if expected is None:
        assert found.height == 0
    else:
        arrival = found["arrival"].to_list()[-1]
        assert (arrival - found["departure"].to_list()[0], arrival) == expected


# --- By hand ---------------------------------------------------------------------------------


def graph(frm, to, directed=True, **columns):
    edges = pl.DataFrame({"source": frm, "target": to, **columns})
    return ec.Graph(edges_df=edges, directed=directed)


def trains():
    """Trains as transit spans, in minutes: U -> V -> W, with a slower direct train."""
    return graph(
        ["U", "V", "V", "U"], ["V", "W", "W", "W"], dep=[0, 11, 14, 5], arr=[10, 20, 22, 30]
    ).set_time("dep", end="arr", span="transit")


def rows(frame, *columns):
    return frame.select(columns).rows()


class TestLatestDeparture:
    def test_trains(self):
        g = trains()
        frame = g.time.latest_departure("W", deadline=25)
        assert rows(frame, "label", "departure", "hops", "via") == [
            ("W", 25, 0, None),
            ("V", 14, 1, 3),
            ("U", 0, 2, 1),
        ]
        # with no deadline, the direct train is the latest
        assert g.time.latest_departure("W").filter(label="U")["departure"].item() == 5
        assert g.time.latest_departure("W", start=1).filter(label="U")["via"].item() == 4

    def test_waits(self):
        g = trains()
        # five minutes to change at V: the train at 14 still works, from the arrival at 10
        assert g.time.latest_departure("W", deadline=25, min_wait=5)["label"].to_list() == [
            "W",
            "V",
        ]
        assert "U" in g.time.latest_departure("W", deadline=25, min_wait=4)["label"].to_list()
        # no more than two minutes at V: only the train at 11
        frame = g.time.latest_departure("W", deadline=25, max_wait=2)
        assert rows(frame, "label", "departure") == [("W", 25), ("V", 14), ("U", 0)]
        assert g.time.path("U", "W", objective="latest", deadline=25, max_wait=2)[
            "edge"
        ].to_list() == [1, 2]

    def test_dates(self):
        g = graph(["A", "B"], ["B", "C"], day=[dt.date(2024, 1, 1), dt.date(2024, 1, 3)]).set_time(
            "day"
        )
        frame = g.time.latest_departure("C", deadline="2024-01-05")
        assert frame.schema["departure"] == pl.Date
        assert frame["departure"].to_list() == [
            dt.date(2024, 1, 5),
            dt.date(2024, 1, 3),
            dt.date(2024, 1, 1),
        ]

    def test_unknown_target(self):
        with pytest.raises(ec.errors.NodeNotFoundError):
            trains().time.latest_departure("Z")


class TestPresenceSpans:
    def friends(self):
        return graph(
            ["A", "B", "C", "A"],
            ["B", "C", "D", "D"],
            directed=False,
            since=[2010, 2014, 2012, 2020],
            until=[2016, 2018, 2014, None],
        ).set_time("since", end="until")

    def test_crossed_while_present(self):
        frame = self.friends().time.earliest_arrival("A")
        assert rows(frame, "label", "arrival", "via") == [
            ("A", None, None),
            ("B", 2010, 1),
            ("C", 2014, 2),
            ("D", 2020, 4),
        ]

    def test_non_strict_by_default(self):
        # A - B is present from 3 and B - C until 4, so both can be crossed at 3
        g = graph(["A", "B"], ["B", "C"], s=[3, 1], e=[5, 4]).set_time("s", end="e")
        assert "journeys non-strict by default" in repr(g.time)
        assert g.time.path("A", "C").rows() == [(1, 1, 2, 3, 3), (2, 2, 3, 3, 3)]
        assert g.time.path("A", "C", strict=True).height == 0

    def test_open_spans_have_no_latest_departure(self):
        # C's friendship with D ended in 2014, but C can tell B until 2015, who tells A
        frame = self.friends().time.latest_departure("D")
        assert rows(frame, "label", "departure", "via") == [
            ("D", None, None),
            ("A", None, 4),
            ("B", 2015, 1),
            ("C", 2015, 2),
        ]
        assert self.friends().time.latest_departure("D", deadline=2030)["departure"][1] == 2030

    def test_the_moment_before_the_end(self):
        g = graph(["A", "B"], ["B", "C"], s=[0, 5], e=[5, 9]).set_time("s", end="e")
        assert g.time.path("A", "C", start=4)["departure"].to_list() == [4, 5]
        assert g.time.path("A", "C", start=5).height == 0
        assert g.time.path("A", "C", objective="latest")["departure"].to_list() == [4, 8]

    def test_datetimes(self):
        day = dt.datetime(2024, 1, 1)
        g = graph(
            ["A", "B"],
            ["B", "C"],
            s=[day, day + dt.timedelta(hours=2)],
            e=[day + dt.timedelta(hours=1), None],
        ).set_time("s", end="e")
        path = g.time.path("A", "C", objective="latest", deadline=day + dt.timedelta(hours=3))
        # The last moment A - B is present is a microsecond before its end
        assert path["departure"].to_list() == [
            day + dt.timedelta(hours=1, microseconds=-1),
            day + dt.timedelta(hours=3),
        ]

    def bouncing(self):
        # B - C is present from 0 on, and C - D only at 50
        return graph(
            ["A", "B", "C"], ["B", "C", "D"], directed=False, s=[0, 0, 50], e=[2, None, 51]
        ).set_time("s", end="e")

    def test_max_wait(self):
        g = self.bouncing()
        # B and C keep the journey going by crossing back and forth, each within 10 of the last
        frame = g.time.earliest_arrival("A", max_wait=10)
        assert rows(frame, "label", "arrival", "hops", "via") == [
            ("A", None, 0, None),
            ("B", 0, 1, 1),
            ("C", 0, 2, 2),
            ("D", 50, 7, 3),
        ]
        path = g.time.path("A", "D", max_wait=10)
        assert path["edge"].to_list() == [1, 2, 2, 2, 2, 2, 3]
        assert path["departure"].to_list() == [0, 0, 10, 20, 30, 40, 50]
        assert g.time.path("A", "D", max_wait=10, objective="fewest_hops").height == 7
        # With no wait at all, or by 49, D is out of reach
        assert g.time.path("A", "D", max_wait=0).height == 0
        assert "D" not in g.time.earliest_arrival("A", max_wait=10, deadline=49)["label"]

    def test_max_wait_backward(self):
        g = self.bouncing()
        frame = g.time.latest_departure("D", max_wait=10)
        assert rows(frame, "label", "departure", "hops", "via") == [
            ("D", None, 0, None),
            ("C", 50, 1, 3),
            ("B", 50, 2, 2),
            ("A", 1, 7, 1),
        ]
        path = g.time.path("A", "D", max_wait=10, objective="latest")
        assert path["departure"].to_list() == [1, 11, 21, 31, 41, 50, 50]
        # Open spans with no deadline have no latest departure
        frame = self.friends().time.latest_departure("D", max_wait=1)
        assert rows(frame, "label", "departure", "via") == [
            ("D", None, None),
            ("A", None, 4),
            ("C", 2013, 3),
        ]

    def test_fastest(self):
        g = graph(["A", "B", "C"], ["B", "C", "D"], s=[0, 3, 10], e=[5, 8, 11]).set_time(
            "s", end="e"
        )
        # Leave A as late as A - B allows, and cross B - C as late as it's present
        fastest = g.time.path("A", "D", objective="fastest")
        assert rows(fastest, "edge", "departure", "arrival") == [(1, 4, 4), (2, 7, 7), (3, 10, 10)]
        assert g.time.path("A", "D")["departure"].to_list() == [0, 3, 10]
        assert g.time.path("A", "D", objective="fastest", max_wait=3).height == 3
        assert g.time.path("A", "D", objective="fastest", max_wait=2).height == 0
        assert g.time.path("A", "D", objective="fastest", min_wait=1)["departure"].to_list() == [
            4,
            7,
            10,
        ]
        # Waiting at least 4 at each node, A - B is left by 2, and the journey takes 8
        four = g.time.path("A", "D", objective="fastest", min_wait=4)
        assert four["departure"].to_list() == [2, 6, 10]
        assert self.friends().time.path("A", "D", objective="fastest")["edge"].to_list() == [4]

    def test_float_times(self):
        g = graph(["A", "B"], ["B", "C"], s=[0.0, 1.5], e=[1.0, 3.0]).set_time("s", end="e")
        # A - B is present until just before 1.0, more than 0.5 before B - C starts
        assert g.time.earliest_arrival("A", max_wait=0.5)["label"].to_list() == ["A", "B"]
        assert g.time.earliest_arrival("A", max_wait=0.6)["arrival"].to_list() == [None, 0.0, 1.5]
        latest = g.time.path("A", "C", objective="latest", max_wait=0.6)
        assert latest["departure"][0] == 2.5 - 1.5 - 2**-53
        fastest = g.time.path("A", "C", objective="fastest")
        assert rows(fastest, "departure") == [(1.0 - 2**-53,), (1.5,)]
        for options in ({"min_wait": 0.1}, {"strict": True}):
            with pytest.raises(NotImplementedError, match="float times and strict=True"):
                g.time.earliest_arrival("A", max_wait=1.0, **options)
            with pytest.raises(NotImplementedError, match="float times and strict=True"):
                g.time.path("A", "C", objective="fastest", **options)
        # Without max_wait=, the other objectives take them
        assert g.time.path("A", "C", min_wait=0.1, strict=True).height == 2


class TestObjectives:
    def test_trains(self):
        g = trains()
        assert g.time.path("U", "W")["edge"].to_list() == [1, 2]
        assert g.time.path("U", "W", objective="latest")["edge"].to_list() == [4]
        assert g.time.path("U", "W", objective="fastest")["edge"].to_list() == [1, 2]
        assert g.time.path("U", "W", objective="fewest_hops")["edge"].to_list() == [4]

    def test_fastest_waits_for_a_later_start(self):
        # leaving at 0 arrives at 9 (after a wait at V); leaving at 6 arrives at 9 too
        g = graph(["U", "U", "V"], ["V", "V", "W"], t=[0, 6, 8], end=[1, 7, 9])
        g.set_time("t", end="end", span="transit")
        fastest = g.time.path("U", "W", objective="fastest")
        assert rows(fastest, "edge", "departure", "arrival") == [(2, 6, 7), (3, 8, 9)]
        assert g.time.path("U", "W")["edge"].to_list() == [1, 3]

    def test_fastest_over_stages_raises(self):
        g = graph(["A"], ["B"], s=["egg"]).set_time("s", order=["egg", "larva"])
        with pytest.raises(ValueError, match="needs durations"):
            g.time.path("A", "B", objective="fastest")

    def test_fewest_hops_ties_go_to_the_earliest_arrival(self):
        g = graph(["A", "A", "B", "A"], ["B", "C", "C", "C"], t=[1, 5, 2, 4]).set_time("t")
        assert g.time.path("A", "C", objective="fewest_hops")["edge"].to_list() == [4]
        assert g.time.path("A", "C")["edge"].to_list() == [1, 3]

    def test_no_journey(self):
        g = trains()
        for objective in ("earliest", "latest", "fastest", "fewest_hops"):
            assert g.time.path("W", "U", objective=objective).height == 0


class TestWaits:
    def test_float_waits_are_exact(self):
        # 0.3 - 0.2 is a little less than 0.1 in floats, as Python has it
        g = graph(["A", "B"], ["B", "C"], t=[0.2, 0.3]).set_time("t")
        assert 0.3 - 0.2 < 0.1
        assert g.time.path("A", "C", min_wait=0.1).height == 0
        assert g.time.path("A", "C", max_wait=0.1).height == 2
        g = graph(["A", "B"], ["B", "C"], t=[0.0, 0.1]).set_time("t")
        assert g.time.path("A", "C", min_wait=0.1).height == 2
        assert g.time.path("A", "C", max_wait=0.09).height == 0

    def test_whole_days_for_dates(self):
        g = graph(["A", "B"], ["B", "C"], day=[dt.date(2024, 1, 1), dt.date(2024, 1, 3)]).set_time(
            "day"
        )
        assert g.time.path("A", "C", min_wait="36h").height == 2
        assert g.time.path("A", "C", min_wait="49h").height == 0
        assert g.time.path("A", "C", max_wait="47h").height == 0
        assert g.time.path("A", "C", max_wait="2d").height == 2

    def test_fractional_waits_over_integers(self):
        g = graph(["A", "B"], ["B", "C"], t=[1, 3]).set_time("t")
        assert g.time.path("A", "C", min_wait=1.5).height == 2
        assert g.time.path("A", "C", min_wait=2.5).height == 0
        assert g.time.path("A", "C", max_wait=1.5).height == 0
        assert g.time.path("A", "C", max_wait=float("inf")).height == 2

    def test_long_waits(self):
        g = graph(["A", "B"], ["B", "C"], t=[1, 3]).set_time("t")
        assert g.time.path("A", "C", max_wait=10**30).height == 2
        assert g.time.path("A", "C", min_wait=10**30).height == 0
        day = dt.datetime(2024, 1, 1)
        g = graph(["A", "B"], ["B", "C"], t=[day, day + dt.timedelta(days=1)]).set_time("t")
        assert g.time.path("A", "C", max_wait=dt.timedelta.max).height == 2


class TestLifetimes:
    def people(self, **options):
        nodes = pl.DataFrame({"id": ["A", "B", "C"], "born": [0, 5, 0], "died": [None, None, 8]})
        edges = pl.DataFrame({"source": ["A", "B", "B"], "target": ["B", "C", "C"], "t": [3, 6, 9]})
        g = ec.Graph(nodes_df=nodes, edges_df=edges, directed=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return g.set_time("t", node_time="born", node_end="died", **options)

    def test_journeys_keep_to_lifetimes(self):
        g = self.people()
        # B is born at 5, after A -> B at 3
        assert g.time.earliest_arrival("A")["label"].to_list() == ["A"]
        assert g.time.earliest_arrival("A", respect_nodes=False)["label"].to_list() == [
            "A",
            "B",
            "C",
        ]
        # C dies at 8, so only B -> C at 6 reaches it
        frame = g.time.latest_departure("C")
        assert rows(frame, "label", "departure", "via") == [("C", None, None), ("B", 6, 2)]
        assert g.time.latest_departure("C", respect_nodes=False)["departure"][1] == 9


# --- Untimed edges present at every time -----------------------------------------------------

# A time before any of the cases', at which a span stands in for an untimed edge
_BEFORE = -1000


@st.composite
def untimed_cases(draw):
    case = draw(cases())
    n, edges, starts, span, lengths, born, died, opts = case
    if span == "transit":
        span = "presence"
        lengths = [max(d, 1) for d in lengths]
    untimed = draw(st.lists(st.booleans(), min_size=len(edges), max_size=len(edges)))
    return n, edges, starts, span, lengths, born, died, opts, untimed


def untimed_graphs(case):
    """The graph with some edges untimed and `untimed="always"`, and the same graph with
    those edges as spans from long before the cases' times on."""
    n, edges, starts, span, lengths, born, died, opts, untimed = case
    nodes = {"id": [f"n{i}" for i in range(n)]}
    if born is not None:
        nodes.update(born=born, died=died)
    if all(untimed):
        # set_time() needs a timed edge to read the kind of times from
        return None
    ends = starts if lengths is None else [s + d for s, d in zip(starts, lengths)]
    graphs = []
    for always in (True, False):
        columns = {
            "source": [f"n{a}" for a, _ in edges],
            "target": [f"n{b}" for _, b in edges],
            "t": [None if u else s for s, u in zip(starts, untimed)]
            if always
            else [_BEFORE if u else s for s, u in zip(starts, untimed)],
            "end": [None if u else e for e, u in zip(ends, untimed)],
        }
        g = ec.Graph(
            nodes_df=pl.DataFrame(nodes, schema_overrides={"born": pl.Int64, "died": pl.Int64}),
            edges_df=pl.DataFrame(columns, schema_overrides={"t": pl.Int64, "end": pl.Int64}),
            directed=opts["directed"],
        )
        options = {"end": "end"}
        if born is not None:
            options.update(node_time="born", node_end="died")
        if always:
            options["untimed"] = "always"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g.set_time("t", **options)
        graphs.append(g)
    return graphs


def before_shown(frame):
    """The frame with the times before the cases' as nulls: no particular time."""
    exprs = []
    for name in ("arrival", "departure"):
        if name in frame.columns:
            exprs.append(
                pl.when(pl.col(name) < _BEFORE // 2).then(None).otherwise(pl.col(name)).alias(name)
            )
    return frame.with_columns(exprs)


@settings(max_examples=300, deadline=None)
@given(untimed_cases())
def test_untimed_edges_are_spans_over_all_time(case):
    graphs = untimed_graphs(case)
    if graphs is None:
        return
    always, spans = graphs
    opts = case[-2]
    kwargs = options(opts)
    # The spans would make the journeys non-strict by default, so strictness is given
    kwargs["strict"] = bool(opts["strict"]) if opts["strict"] is not None else False
    source, target = opts["source"], opts["target"]
    assert always.time.untimed() == [i for i, u in zip(always.get_edge_df()["id"], case[-1]) if u]
    for method, node in (("earliest_arrival", source), ("latest_departure", target)):
        got = getattr(always.time, method)(node, **kwargs)
        expected = before_shown(getattr(spans.time, method)(node, **kwargs))
        assert got.equals(expected)
    objectives = ["earliest", "latest", "fewest_hops"]
    if opts["start"] is not None:
        # From a start, the untimed edges are crossed at the times the spans are
        objectives.append("fastest")
    for objective in objectives:
        got = always.time.path(source, target, objective=objective, **kwargs)
        expected = before_shown(spans.time.path(source, target, objective=objective, **kwargs))
        assert got.equals(expected), objective


class TestUntimedAlways:
    def ties(self, **options):
        edges = pl.DataFrame(
            {
                "source": ["A", "B", "C"],
                "target": ["B", "C", "D"],
                "since": [2010, None, 2018],
                "until": [2016, None, None],
            }
        )
        g = ec.Graph(edges_df=edges)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return g.set_time("since", end="until", **options)

    def test_journeys_cross_them_at_any_time(self):
        g = self.ties(untimed="always")
        frame = g.time.earliest_arrival("A")
        assert rows(frame, "label", "arrival", "via") == [
            ("A", None, None),
            ("B", 2010, 1),
            ("C", 2010, 2),
            ("D", 2018, 3),
        ]
        # From B, C is reached at no particular time
        assert rows(g.time.earliest_arrival("B"), "label", "arrival")[:2] == [
            ("B", None),
            ("C", None),
        ]
        assert rows(g.time.earliest_arrival("B", start=2000), "label", "arrival")[1] == (
            "C",
            2000,
        )
        frame = g.time.latest_departure("A")
        assert rows(frame, "label", "departure") == [("A", None), ("B", 2015), ("C", 2015)]
        assert rows(g.time.path("B", "D", objective="fastest"), "edge", "departure") == [
            (2, 2018),
            (3, 2018),
        ]

    def test_without_it_none_do(self):
        g = self.ties()
        assert g.time.earliest_arrival("A")["label"].to_list() == ["A", "B"]
        assert g.time.path("B", "C").height == 0

    def test_events(self):
        g = graph(["A", "B", "C"], ["B", "C", "D"], t=[1, None, 3])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g.set_time("t", untimed="always")
        # Events are strict, so the untimed edge is crossed just after 1
        assert rows(g.time.path("A", "D"), "departure") == [(1,), (2,), (3,)]
        assert g.time.path("A", "D", max_wait=1).height == 3
        assert g.time.path("A", "D", max_wait=0, strict=False).height == 0
        assert g.time.path("A", "D", objective="fastest")["departure"][0] == 1

    def test_transit(self):
        g = graph(["A", "B", "C"], ["B", "C", "D"], d=[1, None, 5], a=[2, None, 6])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g.set_time("d", end="a", span="transit", untimed="always")
        assert rows(g.time.earliest_arrival("A"), "label", "arrival") == [
            ("A", None),
            ("B", 2),
            ("C", 2),
            ("D", 6),
        ]
        with pytest.raises(NotImplementedError, match="transit spans and untimed edges"):
            g.time.earliest_arrival("A", max_wait=3)
        with pytest.raises(NotImplementedError, match="transit spans and untimed edges"):
            g.time.path("A", "D", objective="fastest")

    def test_waiting_back_around_untimed_edges(self):
        # Searching back from B, the untimed loop at A could be taken earlier and earlier
        g = graph(["A", "A"], ["A", "B"], t=[None, 10])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g.set_time("t", untimed="always")
        frame = g.time.latest_departure("B", min_wait=2, max_wait=3)
        assert rows(frame, "label", "departure", "hops") == [("B", None, 0), ("A", 10, 1)]
        frame = g.time.earliest_arrival("A", min_wait=2, max_wait=3)
        assert rows(frame, "label", "arrival") == [("A", None), ("B", 10)]
