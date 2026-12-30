"""
A graph's clock (`g.time.clock()`): a current time that the changes made under it are stamped
with, for an application that builds a graph as data comes in.

Under a clock, `add_node()`, `add_nodes()`, `add_edge()` and `add_edges()` start lifetimes and
open spans at the clock's time (a node that ended and is added again comes back), and
`set_edge_attrs()` of a tracked attribute starts a new version of each edge it changes. With
history kept, the deletes raise, since they would erase the graph's past. Each call is stamped
with one time, the clock's when it starts, and the step it records keeps that time.
"""

from __future__ import annotations

import datetime as dt
import warnings
from contextlib import contextmanager
from typing import TYPE_CHECKING, Optional

from edgecase._sync import (
    _END,
    _START,
    _Clock,
    _first_value,
    _NodePlan,
    _Plan,
    _record_number,
    _Run,
    _same,
    _value_dtype,
    _write_edges,
    _write_nodes,
)
from edgecase.temporal import _shown, _Times

if TYPE_CHECKING:
    from edgecase.graph import Graph


class _Stamp:
    """The time a call under the clock is stamped with, and the attributes it's written to."""

    __slots__ = (
        "value",
        "key",
        "end",
        "start",
        "end_name",
        "node_time",
        "node_end",
        "open_end",
        "record_as",
        "edges",
        "nodes",
    )

    def __init__(self, graph: "Graph", value, key, end, record_as: Optional[str]):
        # The time as a start takes it, as a key (`None` on a graph without time) and as an
        # end takes it
        self.value, self.key, self.end = value, key, end
        self.record_as = record_as
        config = graph._graph._time_config()
        if config is None:
            self.start, self.end_name = _START, _END
            self.node_time, self.node_end = _START, _END
            self.open_end = None
        else:
            if config["edge_time_from"] is None:
                self.start, self.end_name = config["start"], config["end"]
            else:
                self.start = self.end_name = None  # the edges take their nodes' times
            self.node_time = config["node_time"] or _START
            if config["node_end"] is not None:
                self.node_end = config["node_end"]
            else:
                self.node_end = _END if config["node_time"] is None else None
            self.open_end = config["open_end"]
        # Whether the call stamped edges or nodes
        self.edges = self.nodes = False

    def edge_attrs(self, attributes: Optional[dict]) -> Optional[dict]:
        """An edge's attributes with the clock's time as its start (unless it has one)."""
        if self.start is None and self.record_as is None:
            return attributes
        attrs = dict(attributes) if attributes else {}
        if self.start is not None and self.start not in attrs:
            attrs[self.start] = self.value
            if self.end_name is not None and self.open_end is not None:
                attrs.setdefault(self.end_name, self.open_end)
        if self.record_as is not None:
            attrs[self.record_as] = self.value
        self.edges = True
        return attrs

    def node_attrs(self, attributes: Optional[dict]) -> Optional[dict]:
        """A new node's attributes with the clock's time as its start (unless it has one)."""
        attrs = dict(attributes) if attributes else {}
        if self.node_time not in attrs:
            attrs[self.node_time] = self.value
            if self.node_end is not None and self.open_end is not None:
                attrs.setdefault(self.node_end, self.open_end)
        if self.record_as is not None:
            attrs[self.record_as] = self.value
        self.nodes = True
        return attrs


class GraphClock:
    """
    A graph's clock: where it gives its time from (a time, `"now"` or a function), what it
    keeps (`history`, the `track`ed attributes and the `record_as` attribute), the last time it
    gave, and the stamp of the call being made.
    """

    __slots__ = ("source", "history", "track", "record_as", "last", "stamp")

    def __init__(self, source, history: bool, track: tuple, record_as: Optional[str]):
        self.source = source
        self.history = history
        self.track = track
        self.record_as = record_as
        self.last: Optional[tuple] = None  # (key, value) of the last time given
        self.stamp: Optional[_Stamp] = None

    @property
    def dynamic(self) -> bool:
        return _is_now(self.source) or callable(self.source)

    def shown(self):
        """The time the clock is at, for the step log: the call's, or else the last given."""
        if self.stamp is not None:
            return self.stamp.value
        return None if self.last is None else self.last[1]

    def read(self, graph: "Graph") -> _Stamp:
        """The stamp of a call made now, checking that the clock hasn't gone back."""
        _check_time(graph)
        source = self.source
        raw = _now(graph) if _is_now(source) else source() if callable(source) else source
        value, key, end = _read(graph, raw)
        self.forward(graph, value, key)
        return _Stamp(graph, value, key, end, self.record_as)

    def forward(self, graph: "Graph", value, key) -> None:
        """Raise if `value` (with its key) is before the last time the clock gave."""
        if self.last is not None:
            last_key, last_value = self.last
            if key is not None and last_key is None:
                last_key = _read(graph, last_value)[1]
            try:
                back = key < last_key if key is not None else value < last_value
            except TypeError:
                raise TypeError(
                    f"the clock gave {_shown(value)!r} after {_shown(last_value)!r}, times of "
                    "different kinds"
                ) from None
            if back:
                raise ValueError(
                    f"the clock only moves forward, but {_shown(value)} is before "
                    f"{_shown(last_value)}, where it was"
                )
        self.last = (key, value)

    def refuse_delete(self, graph: "Graph", what: str) -> None:
        """Raise for a delete of nodes or edges, which would erase the history kept."""
        if not self.history:
            return
        if what == "edges":
            config = graph._graph._time_config()
            if config is not None and (config["end"] is None or config["edge_time_from"]):
                return  # an event has nothing to end; removing it is a correction
            raise ValueError(
                "the graph keeps history under a clock; use g.time.end_edges() to end the "
                "edges, or clock(..., history=False) to delete"
            )
        raise ValueError(
            "the graph keeps history under a clock; use g.time.end_nodes() to end the node's "
            "lifetime, or clock(..., history=False) to delete"
        )

    def describe(self) -> str:
        """The summary's line on the clock."""
        source = self.source
        if _is_now(source):
            where = "now"
        elif callable(source):
            where = "from a function"
        else:
            where = f"at {_shown(self.last[1])}" if self.last is not None else "set"
        if self.dynamic and self.last is not None:
            where += f" (last {_shown(self.last[1])})"
        notes = ["history kept" if self.history else "no history"]
        if self.track:
            notes.append("tracking " + ", ".join(repr(t) for t in self.track))
        if self.record_as is not None:
            notes.append(f"recording {self.record_as!r}")
        return f"{where}; {', '.join(notes)}"


def _is_now(source) -> bool:
    return isinstance(source, str) and source == "now"


def _check_time(graph: "Graph") -> None:
    config = graph._graph._time_config()
    if config is not None and config["span"] == "transit" and config["end"] is not None:
        raise ValueError(
            "the graph's spans are trips (span='transit'), but a clock keeps spans of presence"
        )


def _now(graph: "Graph"):
    """The time now, as the graph keeps times."""
    config = graph._graph._time_config()
    if config is None:
        return dt.datetime.now(dt.timezone.utc)
    times = _Times(graph, config)
    if times.kind == "datetime":
        return dt.datetime.now(times.tzinfo) if times.aware else dt.datetime.now()
    if times.kind == "date":
        return dt.date.today()
    raise ValueError(
        f"clock('now') needs a graph of datetimes or dates, but its times are {times.kind}s"
    )


def _read(graph: "Graph", raw) -> tuple:
    """A time given to the clock as `(start value, key, end value)` (the key is `None` on a graph
    without time, where a string is read as a date or a datetime)."""
    config = graph._graph._time_config()
    if config is None:
        if isinstance(raw, str):
            raw = _parse(raw)
        value = _first_value(raw, "t")
        return value, None, value
    return _Clock(graph, config).at(raw, "t")


def _parse(text: str):
    """A string given to the clock of a graph without time, as a date or a datetime."""
    stripped = text.strip()
    try:
        if len(stripped) <= 10:
            return dt.date.fromisoformat(stripped)
        return dt.datetime.fromisoformat(stripped)
    except ValueError:
        raise ValueError(
            f"the graph has no time yet, so the clock reads {text!r} as an ISO date or "
            "datetime, which it isn't"
        ) from None


# --- Setting the clock -----------------------------------------------------------------------


def set_clock(graph: "Graph", t, history=None, track=None, record_as=None) -> "Graph":
    """Set, move or stop the graph's clock (`g.time.clock()`)."""
    if t is None:
        if history is not None or track is not None or record_as is not None:
            raise ValueError("clock(None) stops the clock, so it takes no settings")
        graph._clock = None
        return graph
    if history is not None and not isinstance(history, bool):
        raise TypeError(f"history= must be True or False, not {type(history).__name__}")
    if track is not None:
        if isinstance(track, str):
            track = (track,)
        elif isinstance(track, (list, tuple)) and all(isinstance(n, str) for n in track):
            track = tuple(dict.fromkeys(track))
        else:
            raise TypeError("track= must be an attribute name or a list of them")
    if record_as is not None and not isinstance(record_as, str):
        raise TypeError(f"record_as= must be an attribute name, not {type(record_as).__name__}")
    old = graph._clock
    clock = GraphClock(
        t,
        history if history is not None else (old.history if old else True),
        track if track is not None else (old.track if old else ()),
        record_as if record_as is not None else (old.record_as if old else None),
    )
    clock.last = old.last if old is not None else None
    rg = graph._graph
    config = rg._time_config()
    if config is None and rg.num_edges():
        raise ValueError(
            "the graph has edges but no time; set_time() says which attributes hold their "
            "times, and then a clock can stamp the changes"
        )
    _check_time(graph)
    if not clock.history and clock.track:
        raise ValueError("track= keeps versions of edges, which history=False doesn't keep")
    if config is not None:
        times = {config["start"], config["end"], config["node_time"], config["node_end"]}
        for name in (*clock.track, clock.record_as):
            if name is not None and name in times:
                raise ValueError(
                    f"{name!r} holds the graph's times, so the clock can't track it or record "
                    "its time there"
                )
    if _is_now(t):
        _now(graph)  # to raise now for a graph that can't say what time it is
    elif not callable(t):
        value, key, _ = _read(graph, t)
        clock.forward(graph, value, key)
    graph._clock = clock
    return graph


# --- Stamping changes ------------------------------------------------------------------------


@contextmanager
def stamping(graph: "Graph"):
    """
    Stamp a call made under the graph's clock: fix the time (once for the whole call, with the
    calls it makes), and once the call is done, give the graph the time configuration its
    stamps need (spans of `valid_from` and `valid_to`, if it had no time).
    """
    clock = graph._clock
    if clock.stamp is not None:
        yield clock.stamp
        return
    stamp = clock.read(graph)
    rg = graph._graph
    config = rg._time_config()
    # A graph without time, or without lifetimes, is given them once the call is done
    needs_time = config is None or (
        config["node_time"] is None and config["edge_time_from"] is None
    )
    mark = rg._addition_mark()
    steps, n_steps = graph._steps, len(graph._steps)
    clock.stamp = stamp
    try:
        yield stamp
    finally:
        clock.stamp = None
    if needs_time and (stamp.edges or stamp.nodes):
        run = _Run(graph, "clock", count=False)
        run.mark = mark
        if config is None:
            run.start, run.end, run.new_config = _START, _END, {}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if stamp.nodes:
                    run.node_names(None, None)
                run.wrote_times = True
                run.apply_config()
        except BaseException:
            run.undo()
            if graph._steps is steps:
                del steps[n_steps:]
            raise
    if stamp.key is None and rg._time_config() is not None:
        clock.last = (_read(graph, stamp.value)[1], stamp.value)


def ended_at(graph: "Graph", node_id: int):
    """The time a node ended, as a key (`None` if it's current or the graph has no ends)."""
    config = graph._graph._time_config()
    if config is None or config["node_end"] is None:
        return None
    ids, _, ends, _ = graph._graph._node_time_keys()
    return ends[ids.index(node_id)]


def reopen(graph: "Graph", label: str, attributes: Optional[dict]) -> bool:
    """Bring back a node that ended, as `add_node()` under a clock does: its lifetime reopens at
    the clock's time, with a gap from when it ended. `False` if the node is current."""
    stamp = graph._clock.stamp
    rg = graph._graph
    node_id = rg.id_from_label(label)
    if ended_at(graph, node_id) is None:
        return False
    run = _Run(graph, "add_node", count=False)
    run.node_names(None, None)
    ids, _, ends, gaps = rg._node_time_keys()
    i = ids.index(node_id)
    end = ends[i]
    if stamp.key < end:
        raise ValueError(
            f"node {label!r} ended after the clock's time ({_shown(stamp.value)}), so it can't "
            "come back then"
        )
    plan = _NodePlan()
    edit = dict(attributes) if attributes else {}
    edit[run.node_end] = run.open_end
    if stamp.record_as is not None:
        edit[stamp.record_as] = stamp.value
    plan.edits[node_id] = edit
    if stamp.key > end:
        plan.gaps[node_id] = list(gaps[i]) + [(end, stamp.key)]
    plan.returned.append(node_id)
    plan.record = _record_number({k: _value_dtype(v) for k, v in edit.items() if v is not None})
    try:
        _write_nodes(run, plan, first=True)
    except BaseException:
        run.undo()
        raise
    return True


def set_edge_attrs(graph: "Graph", name: str, ids: list, values: list, chosen: bool) -> None:
    """
    `set_edge_attrs()` under a clock: a tracked attribute, on a graph keeping history, starts a
    new version of each current edge whose value changes, from the clock's time (an edge that
    started then is edited in place). `chosen` says whether the edges were given by ID, for
    which an ended edge raises (otherwise it's left as history).
    """
    clock = graph._clock
    stamp = clock.stamp
    rg = graph._graph
    config = rg._time_config()
    record_as = stamp.record_as
    tracked = (
        clock.history
        and name in clock.track
        and config is not None
        and config["end"] is not None
        and config["edge_time_from"] is None
    )
    if not tracked:
        rg.set_edge_attr_many(name, ids, values)
        if record_as is not None and ids:
            rg.set_edge_attr_many(record_as, ids, [stamp.value] * len(ids))
        return
    run = _Run(graph, "set_edge_attrs")
    run.edge_names(None, None)
    edge_ids, sources, targets, starts, ends, _ = rg._edge_state([])
    state = {i: (s, t, a, b) for i, s, t, a, b in zip(edge_ids, sources, targets, starts, ends)}
    current = dict(zip(ids, rg._edge_attr_dicts(ids)))
    plan = _Plan()
    in_place: dict = {}
    for edge_id, value in zip(ids, values):
        source, target, start, end = state[edge_id]
        attrs, weight = current[edge_id]
        attrs = attrs or {}
        old = weight if name == "weight" else attrs.get(name)
        if _same(old, value):
            continue
        if start is None:
            in_place[edge_id] = value
            continue
        if end is not None:
            if chosen:
                raise ValueError(
                    f"edge {edge_id} has ended, so its {name!r} can't change under a clock that "
                    "keeps history"
                )
            continue
        if start > stamp.key:
            raise ValueError(
                f"edge {edge_id} starts after the clock's time ({_shown(stamp.value)}), so its "
                f"{name!r} can't change then"
            )
        if start == stamp.key:
            in_place[edge_id] = value
            continue
        new = dict(attrs)
        new_weight = weight
        if name == "weight":
            new_weight = value
        else:
            new[name] = value
        new[run.start] = stamp.value
        if run.open_end is not None:
            new[run.end] = run.open_end
        else:
            new.pop(run.end, None)
        if record_as is not None:
            new[record_as] = stamp.value
        plan.ends[edge_id] = stamp.end
        plan.versions.append((source, target, new_weight, new, edge_id))
        plan.changed.append((edge_id, -len(plan.versions)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if in_place:
                run.save_edges(in_place)
                rg.set_edge_attr_many(name, list(in_place), list(in_place.values()))
                if record_as is not None:
                    rg.set_edge_attr_many(record_as, list(in_place), [stamp.value] * len(in_place))
            if plan.versions:
                first = plan.versions[0]
                value = first[2] if name == "weight" else first[3][name]
                record = 0 if name == "weight" else _record_number({name: _value_dtype(value)})
                _write_edges(run, plan, record)
            run.finish()
        except BaseException:
            run.undo()
            raise
