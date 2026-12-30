"""Tests for building a graph under a clock: g.time.clock(), the times it stamps on add_node(),
add_nodes(), add_edge(), add_edges(), set_edge_attrs(), end_edges() and end_nodes(), the deletes
it refuses, and the step log's times."""

import datetime as dt

import edgecase as ec
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.test_sync import feed_of, history, random_snapshots, state

D = dt.date


def lifetimes(g):
    return sorted(g.time.node_lifetimes().select("label", "start", "end").rows(), key=repr)


def built():
    """Three nodes and two edges on 1 March, then A to B ended and A to C added on the 4th."""
    g = (
        ec.Graph(directed=True)
        .time.clock("2024-03-01")
        .add_nodes(["A", "B", "C"])
        .add_edges([("A", "B"), ("B", "C")])
        .time.clock("2024-03-04")
    )
    g.time.end_edges(1)
    g.add_edge("A", "C")
    return g


class TestBuilding:
    def test_changes_are_stamped(self):
        g = built()
        assert history(g) == [
            ("A", "B", D(2024, 3, 1), D(2024, 3, 4)),
            ("A", "C", D(2024, 3, 4), None),
            ("B", "C", D(2024, 3, 1), None),
        ]
        assert lifetimes(g) == [(label, D(2024, 3, 1), None) for label in "ABC"]
        assert history(g.time.at(D(2024, 3, 2))) == [
            ("A", "B", D(2024, 3, 1), D(2024, 3, 4)),
            ("B", "C", D(2024, 3, 1), None),
        ]
        config = g._graph._time_config()
        assert (config["start"], config["end"], config["span"]) == (
            "valid_from",
            "valid_to",
            "presence",
        )

    def test_the_calls_are_recorded_as_written(self):
        g = built()
        assert [s.code for s in g.steps] == [
            "G.add_nodes(['A', 'B', 'C'])",
            "G.add_edges([('A', 'B'), ('B', 'C')])",
            "G.time.end_edges(1, at=datetime.date(2024, 3, 4))",
            "G.add_edge('A', 'C')",
        ]

    def test_steps_keep_the_clock(self):
        g = built()
        assert [s.clock for s in g.steps] == [D(2024, 3, 1)] * 2 + [D(2024, 3, 4)] * 2
        assert g.steps.to_dicts()[0]["clock"] == "2024-03-01"
        assert "add_edge()  at 2024-03-04" in repr(g.steps)
        assert ec.Graph().add_node("a").steps.to_dicts()[0]["clock"] is None

    def test_print_steps_shows_the_clock(self, capsys):
        built().print_steps()
        assert "end_edges()  at 2024-03-04" in capsys.readouterr().out

    def test_given_times_are_kept(self):
        g = ec.Graph(directed=True).time.clock(5)
        g.add_edge("a", "b", auto_create_nodes=True, valid_from=2)
        g.add_node("c", valid_from=1)
        assert history(g) == [("a", "b", 2, None)]
        assert lifetimes(g) == [("a", 5, None), ("b", 5, None), ("c", 1, None)]

    def test_a_graph_of_events(self):
        g = (
            ec.Graph(directed=True)
            .add_edges([("a", "b", {"ts": 0})], auto_create_nodes=True)
            .set_time("ts")
        )
        g.time.clock(3)
        g.add_edge("b", "a").add_edge("a", "b", ts=1)
        rows = sorted(g.get_edge_df(labels=True).select("source", "target", "ts").rows())
        assert rows == [("a", "b", 0), ("a", "b", 1), ("b", "a", 3)]
        # An event has nothing to end, so it can be deleted
        g.delete_edge_by_id(1)
        assert g.count_edges() == 2
        with pytest.raises(ValueError, match="end_nodes"):
            g.delete_node("a")

    @settings(max_examples=40, deadline=None)
    @given(st.lists(st.tuples(st.integers(0, 4), st.integers(0, 4), st.integers(0, 3))))
    def test_events_match_explicit_times(self, calls):
        calls = sorted(calls, key=lambda c: c[2])
        given_times = (
            ec.Graph(directed=True)
            .add_edges([("n0", "n1", {"ts": 0})], auto_create_nodes=True)
            .set_time("ts")
        )
        clocked = (
            ec.Graph(directed=True)
            .add_edges([("n0", "n1", {"ts": 0})], auto_create_nodes=True)
            .set_time("ts")
        )
        for s, d, t in calls:
            given_times.add_edge(f"n{s}", f"n{d}", ts=t, auto_create_nodes=True)
            clocked.time.clock(t).add_edge(f"n{s}", f"n{d}", auto_create_nodes=True)
        columns = ["source", "target", "ts"]
        assert (
            clocked.get_edge_df(labels=True).select(columns).rows()
            == given_times.get_edge_df(labels=True).select(columns).rows()
        )

    @settings(max_examples=40, deadline=None)
    @given(st.integers(0, 10_000))
    def test_a_session_gives_the_history_a_feed_gives(self, seed):
        feed = feed_of(random_snapshots(seed))
        if not feed.height:
            return
        fed = ec.Graph(directed=True)
        fed.time.apply_changes(feed)
        g = ec.Graph(directed=True)
        current = {}
        for at, op, s, d, x in feed.iter_rows():
            g.time.clock(at, track="x")
            if op == "insert":
                g.add_edge(s, d, auto_create_nodes=True, x=x)
                current[s, d] = g.get_edge_ids()[-1]
            elif op == "delete":
                g.time.end_edges(current.pop((s, d)))
            else:
                g.set_edge_attrs("x", x, edge_ids=[current[s, d]])
                current[s, d] = max(g.find_edge_ids(s, d))
        assert history(g, "x") == history(fed, "x")

    def test_views_and_copies_have_no_clock(self):
        g = built()
        for other in (g.time.at(D(2024, 3, 2)), g.subgraph([1, 2]), g.time.window(None, None)):
            assert other._clock is None
            other.add_node("Z")
            assert "Z" not in g.get_node_df()["label"].to_list()

    def test_now_and_functions(self):
        g = ec.Graph().time.clock("now").add_node("a")
        start = g.get_node_df()["valid_from"][0]
        assert start.tzinfo is not None
        assert abs(dt.datetime.now(dt.timezone.utc) - start) < dt.timedelta(minutes=5)
        days = ec.Graph(directed=True).add_edges(
            [("a", "b", {"d": D(2024, 1, 1)})], auto_create_nodes=True
        )
        days.set_time("d").time.clock("now").add_edge("b", "a")
        assert days.get_edge_df()["d"].to_list()[-1] == D.today()
        numbers = (
            ec.Graph(directed=True)
            .add_edges([("a", "b", {"t": 1})], auto_create_nodes=True)
            .set_time("t")
        )
        with pytest.raises(ValueError, match="datetimes or dates"):
            numbers.time.clock("now")

        times = iter([10, 20, 15])
        g = ec.Graph().time.clock(lambda: next(times)).add_node("a").add_node("b")
        before = state(g)
        with pytest.raises(ValueError, match="only moves forward, but 15 is before 20"):
            g.add_node("c")
        assert state(g) == before
        assert lifetimes(g) == [("a", 10, None), ("b", 20, None)]

    def test_a_call_is_stamped_once(self):
        times = iter(range(1, 100))
        g = ec.Graph(directed=True).time.clock(lambda: next(times))
        g.add_edges([("a", "b"), ("b", "c"), ("c", "a")], auto_create_nodes=True)
        assert {row[2] for row in history(g)} == {1}
        assert {row[1] for row in lifetimes(g)} == {1}


class TestClock:
    def test_it_only_moves_forward(self):
        g = built()
        with pytest.raises(ValueError, match="only moves forward"):
            g.time.clock("2024-03-02")
        assert g.time.clock("2024-03-04") is g

    def test_settings_stay_until_changed(self):
        g = ec.Graph().time.clock(1, history=False, track=None, record_as="seen")
        g.time.clock(2)
        assert (g._clock.history, g._clock.record_as) == (False, "seen")
        g.time.clock(None)
        assert g._clock is None
        g.time.clock(3)
        assert (g._clock.history, g._clock.track, g._clock.record_as) == (True, (), None)

    def test_errors(self):
        with pytest.raises(ValueError, match="edges but no time"):
            ec.Graph().add_edge("a", "b", auto_create_nodes=True).time.clock(1)
        transit = ec.Graph(directed=True).add_edges(
            [("a", "b", {"s": 1, "e": 2})], auto_create_nodes=True
        )
        with pytest.raises(ValueError, match="trips"):
            transit.set_time("s", end="e", span="transit").time.clock(1)
        with pytest.raises(ValueError, match="history=False"):
            ec.Graph().time.clock(1, history=False, track="x")
        with pytest.raises(TypeError, match="history="):
            ec.Graph().time.clock(1, history="yes")
        with pytest.raises(TypeError, match="track="):
            ec.Graph().time.clock(1, track=[1])
        with pytest.raises(ValueError, match="holds the graph's times"):
            built().time.clock("2024-03-05", record_as="valid_from")
        with pytest.raises(ValueError, match="ISO date"):
            ec.Graph().time.clock("tomorrow")
        with pytest.raises(ValueError, match="takes no settings"):
            ec.Graph().time.clock(None, history=False)
        with pytest.raises(TypeError, match="needs at="):
            ec.Graph().time.end_edges(1)

    def test_a_failed_call_leaves_the_graph(self):
        g = ec.Graph(directed=True).time.clock(1)
        with pytest.raises(TypeError):
            g.add_edges([("a", "b"), ("b",)], auto_create_nodes=True)
        assert g._graph._time_config() is None and g.count_nodes() == 0
        assert len(g.steps) == 0

    def test_summary(self):
        g = built()
        g.time.clock("2024-03-05", track=["status"], record_as="seen")
        assert "  clock:  at 2024-03-05; history kept, tracking 'status', recording 'seen'" in (
            repr(g.time)
        )
        assert repr(ec.Graph().time.clock(D(2024, 1, 1)).time) == (
            "<TimeAccessor: no time is set yet; the clock (at 2024-01-01; history kept) sets it "
            "with the first change>"
        )
        assert "now (last " in repr(ec.Graph().time.clock("now").add_node("a").time)


class TestNodes:
    def test_an_ended_node_comes_back(self):
        g = ec.Graph(directed=True).time.clock(1).add_nodes(["a", "b"]).add_edge("a", "b")
        g.time.clock(3)
        g.time.end_nodes("b", end_edges=True)
        g.time.clock(5)
        g.add_node("b").add_edge("a", "b")
        assert lifetimes(g) == [("a", 1, None), ("b", 1, 3), ("b", 5, None)]
        assert history(g) == [("a", "b", 1, 3), ("a", "b", 5, None)]
        assert g.steps[3].kind == "mutate" and g.steps[3].delta.nodes_mutated == ["b"]
        # add_nodes() brings ended nodes back too, and a current one still clashes
        g.time.clock(6).time.end_nodes("b")
        g.time.clock(8).add_nodes(["b", "c"])
        assert lifetimes(g)[-2:] == [("b", 8, None), ("c", 8, None)]
        with pytest.raises(ValueError, match="already exists"):
            g.add_nodes(["a"])
        with pytest.raises(ValueError, match="already exists"):
            g.add_node("a")

    def test_a_node_coming_back_at_its_end(self):
        g = ec.Graph().time.clock(1).add_node("a")
        g.time.clock(2).time.end_nodes("a")
        g.add_node("a")
        assert lifetimes(g) == [("a", 1, None)]

    def test_a_node_cant_come_back_before_its_end(self):
        g = ec.Graph().time.clock(1).add_node("a")
        g.time.end_nodes("a", at=4)
        with pytest.raises(ValueError, match="ended after the clock's time"):
            g.time.clock(2).add_node("a")


class TestHistory:
    def test_deletes_raise(self):
        g = built()
        before = state(g)
        nodes = [
            lambda: g.delete_node("A"),
            lambda: g.select_nodes_by_id([1]).delete_nodes_ws(),
            lambda: g.merge_nodes(["A", "B"]),
        ]
        edges = [
            lambda: g.delete_edge("A", "C"),
            lambda: g.delete_edge_by_id(1),
            lambda: g.select_edges_by_id([1]).delete_edges_ws(),
            lambda: g.remove_selfloops(),
            lambda: g.remove_duplicate_edges(),
        ]
        for call in nodes:
            with pytest.raises(ValueError, match="use g.time.end_nodes"):
                call()
        for call in edges:
            with pytest.raises(ValueError, match="use g.time.end_edges"):
                call()
        g.clear_selection()
        assert state(g) == before

    def test_without_history(self):
        g = ec.Graph(directed=True).time.clock(1, history=False)
        g.add_edges([("a", "b"), ("b", "c")], auto_create_nodes=True)
        g.time.clock(2).set_edge_attrs("x", 1, edge_ids=[1])
        g.delete_edge_by_id(2).delete_node("c")
        assert history(g, "x") == [("a", "b", 1, None, 1)]

    def test_tracked_attributes_start_versions(self):
        g = ec.Graph(directed=True).time.clock(1, track="status")
        g.add_edges([("a", "b"), ("b", "c")], auto_create_nodes=True, status="up")
        g.time.clock(3)
        g.set_edge_attrs("status", "down", edge_ids=[1])
        # A second change at the same time edits the version in place
        g.set_edge_attrs("status", "slow", edge_ids=[3])
        # Untracked attributes and unchanged values are edited in place
        g.set_edge_attrs("color", "red")
        g.set_edge_attrs("status", "up", edge_ids=[2])
        assert history(g, "status", "color") == [
            ("a", "b", 1, 3, "up", "red"),
            ("a", "b", 3, None, "slow", "red"),
            ("b", "c", 1, None, "up", "red"),
        ]
        # An ended edge given by ID raises; chosen otherwise, it's left as history
        with pytest.raises(ValueError, match="has ended"):
            g.time.clock(4).set_edge_attrs("status", "x", edge_ids=[1])
        g.set_edge_attrs("status", "gone")
        assert history(g, "status") == [
            ("a", "b", 1, 3, "up"),
            ("a", "b", 3, 4, "slow"),
            ("a", "b", 4, None, "gone"),
            ("b", "c", 1, 4, "up"),
            ("b", "c", 4, None, "gone"),
        ]

    def test_tracked_weights_and_untimed_edges(self):
        g = ec.Graph(directed=True, weighted=True).add_edge("u", "v", auto_create_nodes=True)
        g.add_edge("a", "b", auto_create_nodes=True, weight=1.0, t=0, e=None)
        g.set_time("t", end="e")
        g.time.clock(2, track="weight")
        g.set_edge_attrs("weight", 5.0)
        rows = g.get_edge_df(labels=True).select("source", "target", "weight", "t", "e").rows()
        assert sorted(rows, key=repr) == sorted(
            [("u", "v", 5.0, None, None), ("a", "b", 1.0, 0, 2), ("a", "b", 5.0, 2, None)],
            key=repr,
        )

    def test_record_as(self):
        g = ec.Graph(directed=True).time.clock(1, record_as="seen")
        g.add_edge("a", "b", auto_create_nodes=True, valid_from=0)
        g.time.clock(4)
        g.time.end_edges(1, at=3)
        g.time.end_nodes("b")
        edges = g.get_edge_df(labels=True).select("valid_from", "valid_to", "seen").rows()
        assert edges == [(0, 3, 4)]
        node_rows = g.get_node_df().select("label", "seen").rows()
        assert node_rows == [("a", 1), ("b", 4)]

    def test_end_nodes_records_the_edges_it_ends(self):
        g = ec.Graph(directed=True).time.clock(1, record_as="seen")
        g.add_edge("a", "b", auto_create_nodes=True)
        g.time.clock(2)
        g.time.end_nodes("b", end_edges=True)
        assert g.get_edge_df(labels=True).select("valid_to", "seen").rows() == [(2, 2)]

    def test_reverting_an_ending(self):
        g = built()
        before = state(g)
        g.time.clock("2024-03-06")
        g.time.end_nodes("C", end_edges=True)
        g.time.revert_last()
        assert state(g) == before


def test_shiny_style_batches():
    """Each batch moves the clock to its time and applies its changes."""
    batches = [
        (dt.datetime(2024, 3, 1, 8), [("A", "B"), ("B", "C")], []),
        (dt.datetime(2024, 3, 1, 9), [("C", "D")], ["B"]),
    ]
    g = ec.Graph(directed=True)
    for received_at, links, closed in batches:
        g.time.clock(received_at).add_edges(links, auto_create_nodes=True)
        if closed:
            g.time.end_nodes(closed, end_edges=True)
    nine = dt.datetime(2024, 3, 1, 9)
    assert history(g) == [
        ("A", "B", dt.datetime(2024, 3, 1, 8), nine),
        ("B", "C", dt.datetime(2024, 3, 1, 8), nine),
        ("C", "D", nine, None),
    ]
    assert g.time.at(nine).count_edges() == 1
    assert isinstance(g.get_node_df()["valid_from"].dtype, pl.Datetime)
