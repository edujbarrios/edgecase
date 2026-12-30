//! Journeys over presence spans with `max_wait`, and the fastest journeys over presence spans.
//!
//! A presence span can be crossed at any key while it's present, so the keys at which journeys
//! reach a node make intervals, and these searches carry them whole. A piece is a node and an
//! interval of keys it's reached at (or, searching backward, left at), all in the same number of
//! hops, by the same hop from the same piece before it. After arriving anywhere from `x` to `y`,
//! a journey can leave at any key from `lower(x)` to `upper(y)`, as the waits allowed after
//! consecutive arrivals overlap: for integer keys since `min_wait` is at most `max_wait`, and for
//! float keys since these searches only take waits that let a journey leave as it arrives
//! (`strict=False` with no `min_wait`; see `takes()`).
//!
//! Each node keeps the keys it's been reached at, with the fewest hops to each (its `Cover`), and
//! a piece goes on only with the keys it reaches in fewer hops. The heap gives the pieces in order
//! of their first key (or their last, searching backward), so the first piece to reach a node has
//! its earliest arrival (or latest departure), with the fewest hops to it.
//!
//! An edge that's present from some key on lets a journey go back and forth across it, a little
//! later each time, without end. After the last key at which anything starts or stops, only the
//! time changes, so a journey still going then can wait as little as it may at each node, and
//! takes no more hops than there are nodes: the searches forward stop at `horizon()`, by which
//! every node is reached that ever will be, by its fewest hops and by its fastest journey.
//! Searching backward, an untimed edge (under `untimed="always"`) is present back through all
//! time, and before the first such key, a journey can wait the least it may at each node just
//! the same: the searches backward stop at `floor()`.

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BinaryHeap};

use super::{float_wait, Gap, Limits, Net, Step, TimeKind, INF, NEG, NONE};

/// Keys at which a search reaches `node` (forward) or leaves it (backward), all from `x` to `y`,
/// in `hops` hops, the last of them (or the first) `hop`, from the piece `parent` before it (or
/// after it), or `NONE` at the root
#[derive(Clone, Copy, Debug)]
struct Piece {
    node: u32,
    x: i128,
    y: i128,
    hops: u32,
    hop: u32,
    parent: u32,
}

/// What a search forward settles first
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Order {
    /// The earliest arrival, then the fewest hops
    Arrival,
    /// The fewest hops, then the earliest arrival
    Hops,
}

/// An item on a search's heap, which gives the least `key` first
struct Pending<K, T> {
    key: K,
    item: T,
}

impl<K: Ord, T> PartialEq for Pending<K, T> {
    fn eq(&self, other: &Self) -> bool {
        self.key == other.key
    }
}

impl<K: Ord, T> Eq for Pending<K, T> {}

impl<K: Ord, T> PartialOrd for Pending<K, T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<K: Ord, T> Ord for Pending<K, T> {
    fn cmp(&self, other: &Self) -> Ordering {
        other.key.cmp(&self.key)
    }
}

/// A float ordered by `total_cmp`, for the heap
#[derive(Clone, Copy, Debug)]
struct Total(f64);

impl PartialEq for Total {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Total {}

impl PartialOrd for Total {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Total {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// The keys a node has been reached at, as disjoint intervals, each with the fewest hops to it:
/// `start -> (end, hops)`
#[derive(Default)]
struct Cover(BTreeMap<i128, (i128, u32)>);

impl Cover {
    /// The parts of `[x, y]` not yet reached in `hops` hops or fewer, in order
    fn gaps(&self, x: i128, y: i128, hops: u32) -> Vec<(i128, i128)> {
        let mut out = Vec::new();
        // The first key of `[x, y]` not yet accounted for, or `None` once they all are
        let mut at = Some(x);
        let from = self.0.range(..=x).next_back().map_or(x, |(&s, _)| s);
        for (&s, &(e, h)) in self.0.range(from..=y) {
            let Some(a) = at else { break };
            if e < a || h > hops {
                continue;
            }
            if s > a {
                out.push((a, s - 1));
            }
            at = e.checked_add(1).filter(|&next| next <= y);
        }
        if let Some(a) = at {
            out.push((a, y));
        }
        out
    }

    /// Mark the keys from `x` to `y` as reached in `hops` hops
    fn set(&mut self, x: i128, y: i128, hops: u32) {
        let from = self.0.range(..=x).next_back().map_or(x, |(&s, _)| s);
        let overlapping: Vec<(i128, (i128, u32))> = self
            .0
            .range(from..=y)
            .filter(|(_, &(e, _))| e >= x)
            .map(|(&s, &v)| (s, v))
            .collect();
        for (s, (e, h)) in overlapping {
            self.0.remove(&s);
            if s < x {
                self.0.insert(s, (x - 1, h));
            }
            if e > y {
                self.0.insert(y + 1, (e, h));
            }
        }
        self.0.insert(x, (y, hops));
    }
}

/// Whether these searches take the waits: any for integer keys, and for float keys, those that
/// let a journey leave as it arrives, so that the departures after each arrival start with it
pub(super) fn takes(gap: Gap) -> bool {
    match gap {
        Gap::Int { .. } => true,
        Gap::Float { strict, min, .. } => !strict && min <= 0.0,
    }
}

/// Whether no departure is allowed after any arrival (`min_wait` rounds up past `max_wait`)
fn shut(gap: Gap) -> bool {
    matches!(gap, Gap::Int { min, max: Some(max) } if min > max)
}

/// The departures allowed after arriving at any key from `x` to `y`
fn leave(gap: Gap, x: i128, y: i128) -> Option<(i128, i128)> {
    (!shut(gap)).then(|| (gap.lower(x), gap.upper(y)))
}

/// The arrivals that allow a departure at some key from `p` to `q`
fn arrive(gap: Gap, p: i128, q: i128) -> Option<(i128, i128)> {
    (!shut(gap)).then(|| (gap.back_upper(p), gap.back_lower(q)))
}

/// The latest arrival a search forward needs (at most the deadline): after `last`, the last key
/// at which an edge, a node's life or the journeys start or stop, a journey can wait the least it
/// may at each node, and reach each node there is in fewer hops than there are nodes
fn horizon(net: &Net, limits: Limits) -> i128 {
    let last = net
        .hops
        .iter()
        .flat_map(|hop| [hop.lo, hop.hi])
        .chain(net.life.iter().flat_map(|&(born, died)| [born, died]))
        .chain([limits.start])
        .filter(|&t| t != NEG && t != INF)
        .max();
    let Some(last) = last else {
        return limits.deadline;
    };
    let until = match limits.gap {
        Gap::Int { min, .. } => {
            let others = net.ids.len().saturating_sub(1) as i128;
            last.saturating_add(min.max(1))
                .saturating_add(min.saturating_mul(others))
        }
        // Waits that let a journey leave as it arrives (see `takes()`)
        Gap::Float { .. } => last.saturating_add(1),
    };
    until.min(limits.deadline)
}

/// The earliest departure a search backward needs (at least the start): before `first`, the
/// first key at which an edge, a node's life or the journeys start or stop, a journey can wait
/// the least it may at each node, and leave each node there is in fewer hops than there are nodes
fn floor(net: &Net, limits: Limits) -> i128 {
    let first = net
        .hops
        .iter()
        .flat_map(|hop| [hop.lo, hop.hi])
        .chain(net.life.iter().flat_map(|&(born, died)| [born, died]))
        .chain([limits.start, limits.deadline])
        .filter(|&t| t != NEG && t != INF)
        .min();
    let Some(first) = first else {
        return limits.start;
    };
    let from = match limits.gap {
        Gap::Int { min, .. } => {
            let others = net.ids.len().saturating_sub(1) as i128;
            first
                .saturating_sub(min.max(1))
                .saturating_sub(min.saturating_mul(others))
        }
        // Waits that let a journey leave as it arrives (see `takes()`)
        Gap::Float { .. } => first.saturating_sub(1),
    };
    from.max(limits.start)
}

/// What a search over pieces finds: the pieces it settles, and the first at each node, or `NONE`
pub(super) struct Spans {
    pieces: Vec<Piece>,
    first: Vec<u32>,
    gap: Gap,
    forward: bool,
}

impl Spans {
    fn new(n: usize, gap: Gap, forward: bool) -> Spans {
        Spans {
            pieces: Vec::new(),
            first: vec![NONE; n],
            gap,
            forward,
        }
    }

    fn settle(&mut self, piece: Piece) -> u32 {
        let index = self.pieces.len() as u32;
        self.pieces.push(piece);
        let first = &mut self.first[piece.node as usize];
        if *first == NONE {
            *first = index;
        }
        index
    }

    /// The first step at each node reached, at its earliest arrival (forward) or its latest
    /// departure (backward)
    pub(super) fn rows(&self) -> Vec<Step> {
        let mut out = Vec::new();
        for &at in self.first.iter().filter(|&&at| at != NONE) {
            let piece = self.pieces[at as usize];
            let time = if self.forward { piece.x } else { piece.y };
            out.push(Step {
                node: piece.node,
                time,
                hops: piece.hops,
                hop: piece.hop,
                dep: time,
                arr: time,
                parent: piece.parent,
            });
        }
        out
    }

    /// The journey from the root to `node` (forward) or from `node` to the root (backward), in
    /// order: back from the first piece at `node`, each hop is crossed at the earliest key
    /// (forward) or the latest (backward) at which the journey can go on from it
    pub(super) fn journey(&self, node: u32) -> Vec<Step> {
        let mut out = Vec::new();
        let mut at = self.first[node as usize];
        if at == NONE {
            return out;
        }
        let first = self.pieces[at as usize];
        let mut t = if self.forward { first.x } else { first.y };
        while at != NONE {
            let piece = self.pieces[at as usize];
            out.push(Step {
                node: piece.node,
                time: t,
                hops: piece.hops,
                hop: piece.hop,
                dep: t,
                arr: t,
                parent: piece.parent,
            });
            if piece.parent != NONE {
                let next = self.pieces[piece.parent as usize];
                t = match self.forward {
                    true => next.x.max(self.gap.back_upper(t)),
                    false => next.y.min(self.gap.upper(t)),
                };
            }
            at = piece.parent;
        }
        if self.forward {
            out.reverse();
        }
        out
    }
}

/// The earliest arrival at each node from `root` (`Order::Arrival`), or the fewest hops to it
/// (`Order::Hops`), or with `stop`, until that node is reached
pub(super) fn forward(
    net: &Net,
    limits: Limits,
    root: u32,
    stop: Option<u32>,
    order: Order,
) -> Spans {
    let gap = limits.gap;
    let until = horizon(net, limits);
    let n = net.ids.len();
    let mut spans = Spans::new(n, gap, true);
    let mut covers: Vec<Cover> = (0..n).map(|_| Cover::default()).collect();
    let mut heap = BinaryHeap::new();
    let push = |heap: &mut BinaryHeap<_>, piece: Piece| {
        let eid = net.hops[piece.hop as usize].eid;
        let hops = piece.hops as i128;
        let key = match order {
            Order::Arrival => (piece.x, hops, eid, piece.hop),
            Order::Hops => (hops, piece.x, eid, piece.hop),
        };
        heap.push(Pending { key, item: piece });
    };
    // The hops from `u`, departing at any key from `lo` to `hi`
    let cross = |heap: &mut BinaryHeap<_>, u: u32, (lo, hi): (i128, i128), hops, parent| {
        let hi = hi.min(net.life[u as usize].1);
        for &h in net.leaving(u) {
            let hop = &net.hops[h as usize];
            if hop.head == root {
                continue;
            }
            let life = net.life[hop.head as usize];
            let x = hop.lo.max(lo).max(life.0);
            let y = hop.hi.min(hi).min(life.1).min(until);
            if x <= y {
                let node = hop.head;
                push(
                    heap,
                    Piece {
                        node,
                        x,
                        y,
                        hops,
                        hop: h,
                        parent,
                    },
                );
            }
        }
    };
    let life = net.life[root as usize];
    cross(&mut heap, root, (limits.start.max(life.0), life.1), 1, NONE);
    while let Some(Pending { item: piece, .. }) = heap.pop() {
        let v = piece.node as usize;
        let gaps = covers[v].gaps(piece.x, piece.y, piece.hops);
        let mut rest = gaps.as_slice();
        // The piece's first key is the least on the heap, so its part from there is settled
        if let Some(&(x, y)) = gaps.first().filter(|&&(x, _)| x == piece.x) {
            rest = &gaps[1..];
            covers[v].set(x, y, piece.hops);
            let at = spans.settle(Piece { x, y, ..piece });
            if stop == Some(piece.node) {
                break;
            }
            if let Some(range) = leave(gap, x, y) {
                cross(&mut heap, piece.node, range, piece.hops + 1, at);
            }
        }
        for &(x, y) in rest {
            push(&mut heap, Piece { x, y, ..piece });
        }
    }
    spans
}

/// The latest departure from each node to `root`, or with `stop`, until that node is reached
pub(super) fn backward(net: &Net, limits: Limits, root: u32, stop: Option<u32>) -> Spans {
    let gap = limits.gap;
    let from = floor(net, limits);
    let n = net.ids.len();
    let mut spans = Spans::new(n, gap, false);
    let mut covers: Vec<Cover> = (0..n).map(|_| Cover::default()).collect();
    let mut heap = BinaryHeap::new();
    let push = |heap: &mut BinaryHeap<_>, piece: Piece| {
        let eid = net.hops[piece.hop as usize].eid;
        let key = (Reverse(piece.y), piece.hops, eid, piece.hop);
        heap.push(Pending { key, item: piece });
    };
    // The hops into `w`, arriving at any key from `lo` to `hi`
    let cross = |heap: &mut BinaryHeap<_>, w: u32, (lo, hi): (i128, i128), hops, parent| {
        let lo = lo.max(net.life[w as usize].0);
        for &h in net.arriving(w) {
            let hop = &net.hops[h as usize];
            if hop.tail == root {
                continue;
            }
            let life = net.life[hop.tail as usize];
            let x = hop.lo.max(lo).max(life.0).max(from);
            let y = hop.hi.min(hi).min(life.1);
            if x <= y {
                let node = hop.tail;
                push(
                    heap,
                    Piece {
                        node,
                        x,
                        y,
                        hops,
                        hop: h,
                        parent,
                    },
                );
            }
        }
    };
    let life = net.life[root as usize];
    cross(&mut heap, root, (NEG, limits.deadline.min(life.1)), 1, NONE);
    while let Some(Pending { item: piece, .. }) = heap.pop() {
        let v = piece.node as usize;
        let gaps = covers[v].gaps(piece.x, piece.y, piece.hops);
        let mut rest = gaps.as_slice();
        // The piece's last key is the greatest on the heap, so its part up to there is settled
        if let Some(&(x, y)) = gaps.last().filter(|&&(_, y)| y == piece.y) {
            rest = &gaps[..gaps.len() - 1];
            covers[v].set(x, y, piece.hops);
            let at = spans.settle(Piece { x, y, ..piece });
            if stop == Some(piece.node) {
                break;
            }
            if let Some(range) = arrive(gap, x, y) {
                cross(&mut heap, piece.node, range, piece.hops + 1, at);
            }
        }
        for &(x, y) in rest {
            push(&mut heap, Piece { x, y, ..piece });
        }
    }
    spans
}

/// Arrivals at `node` at any key from `x` to `y`, by journeys that leave the source at
/// `min(t - c, b)` at the latest for an arrival at `t`; the rest as for a `Piece`
#[derive(Clone, Copy, Debug)]
struct Reach {
    node: u32,
    x: i128,
    y: i128,
    c: i128,
    b: i128,
    hop: u32,
    parent: u32,
}

impl Reach {
    /// The latest departure from the source, for an arrival at `t`
    fn left(&self, t: i128) -> i128 {
        t.saturating_sub(self.c).min(self.b)
    }
}

/// `parts` without the keys from `lo` to `hi`
fn cut(parts: Vec<(i128, i128)>, lo: i128, hi: i128) -> Vec<(i128, i128)> {
    if lo > hi {
        return parts;
    }
    let mut out = Vec::with_capacity(parts.len() + 1);
    for (x, y) in parts {
        if y < lo || x > hi {
            out.push((x, y));
            continue;
        }
        if x < lo {
            out.push((x, lo - 1));
        }
        if y > hi {
            out.push((hi + 1, y));
        }
    }
    out
}

/// The parts of `reach`'s keys at which it leaves the source later than each of `kept` does
fn later(reach: &Reach, kept: &[Reach]) -> Vec<(i128, i128)> {
    let mut parts = vec![(reach.x, reach.y)];
    for k in kept {
        if k.y < reach.x || k.x > reach.y {
            continue;
        }
        // `min(t - c, b) <= min(t - k.c, k.b)` where `t - c` is at most both, or `b` is
        if reach.c >= k.c {
            parts = cut(parts, k.x, k.y.min(k.b.saturating_add(reach.c)));
        }
        if reach.b <= k.b {
            parts = cut(parts, k.x.max(reach.b.saturating_add(k.c)), k.y);
        }
        if parts.is_empty() {
            break;
        }
    }
    parts
}

/// The journey from `source` to `target` that takes the least time (ties go to the earliest
/// arrival), or `None`. Each arrival keeps the latest departure from the source that makes it,
/// and the heap gives the arrivals in order of the time their journeys take, which never falls
/// as the arrival gets later.
pub(super) fn fastest(
    net: &Net,
    limits: Limits,
    source: u32,
    target: u32,
    kind: TimeKind,
) -> Option<Vec<Step>> {
    let gap = limits.gap;
    let until = horizon(net, limits);
    // The least wait at each node, which a journey's latest departure falls behind its arrival by
    let least = match gap {
        Gap::Int { min, .. } => min,
        Gap::Float { .. } => 0,
    };
    let mut reaches: Vec<Reach> = Vec::new();
    let mut kept: Vec<Vec<Reach>> = vec![Vec::new(); net.ids.len()];
    let mut heap = BinaryHeap::new();
    let push = |heap: &mut BinaryHeap<_>, reach: Reach| {
        let dep = reach.left(reach.x);
        let took = match kind {
            TimeKind::Float => (0, Total(float_wait(dep, reach.x))),
            _ => (reach.x - dep, Total(0.0)),
        };
        let eid = net.hops[reach.hop as usize].eid;
        let key = (took, reach.x, eid, reach.hop);
        heap.push(Pending { key, item: reach });
    };
    // The hops from `u`, departing at any key from `lo` to `hi`, after arrivals that leave the
    // source by `left`
    let cross = |heap: &mut BinaryHeap<_>, u: u32, (lo, hi): (i128, i128), (c, b), parent| {
        let hi = hi.min(net.life[u as usize].1);
        for &h in net.leaving(u) {
            let hop = &net.hops[h as usize];
            if hop.head == source {
                continue;
            }
            let life = net.life[hop.head as usize];
            let x = hop.lo.max(lo).max(life.0);
            let y = hop.hi.min(hi).min(life.1).min(until);
            if x <= y {
                let node = hop.head;
                push(
                    heap,
                    Reach {
                        node,
                        x,
                        y,
                        c,
                        b,
                        hop: h,
                        parent,
                    },
                );
            }
        }
    };
    let life = net.life[source as usize];
    cross(
        &mut heap,
        source,
        (limits.start.max(life.0), life.1),
        (0, INF),
        NONE,
    );
    while let Some(Pending { item: reach, .. }) = heap.pop() {
        let v = reach.node as usize;
        let parts = later(&reach, &kept[v]);
        let mut rest = parts.as_slice();
        if let Some(&(x, y)) = parts.first().filter(|&&(x, _)| x == reach.x) {
            rest = &parts[1..];
            let settled = Reach { x, y, ..reach };
            let at = reaches.len() as u32;
            reaches.push(settled);
            kept[v].push(settled);
            if reach.node == target {
                break;
            }
            if let Some(range) = leave(gap, x, y) {
                // Arriving at `t` after `y + least`, the journey left `y` at the latest
                let next = (reach.c + least, reach.b.min(y.saturating_sub(reach.c)));
                cross(&mut heap, reach.node, range, next, at);
            }
        }
        for &(x, y) in rest {
            push(&mut heap, Reach { x, y, ..reach });
        }
    }
    let last = *reaches.last()?;
    if last.node != target {
        return None;
    }
    // Back from the target, each hop is crossed at the latest arrival before it that the wait
    // allows, which left the source the latest
    let mut out = Vec::new();
    let (mut at, mut t) = (reaches.len() as u32 - 1, last.x);
    while at != NONE {
        let reach = reaches[at as usize];
        out.push(Step {
            node: reach.node,
            time: t,
            hops: 0,
            hop: reach.hop,
            dep: t,
            arr: t,
            parent: reach.parent,
        });
        if reach.parent != NONE {
            t = reaches[reach.parent as usize].y.min(gap.back_lower(t));
        }
        at = reach.parent;
    }
    out.reverse();
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn covers_keep_the_fewest_hops() {
        let mut cover = Cover::default();
        assert_eq!(cover.gaps(0, 9, 3), vec![(0, 9)]);
        cover.set(2, 4, 3);
        cover.set(7, INF, 2);
        assert_eq!(cover.gaps(0, 9, 3), vec![(0, 1), (5, 6)]);
        // Two hops improve on the three to 2 to 4, but not on the two from 7 on
        assert_eq!(cover.gaps(0, 9, 2), vec![(0, 6)]);
        assert_eq!(cover.gaps(3, INF, 1), vec![(3, INF)]);
        assert_eq!(cover.gaps(8, INF, 2), vec![]);
        cover.set(3, 8, 1);
        let segments: Vec<_> = cover.0.iter().map(|(&s, &(e, h))| (s, e, h)).collect();
        assert_eq!(segments, vec![(2, 2, 3), (3, 8, 1), (9, INF, 2)]);
        assert_eq!(cover.gaps(NEG, INF, 2), vec![(NEG, 2)]);
    }

    #[test]
    fn later_departures() {
        let reach = |x, y, c, b| Reach {
            node: 0,
            x,
            y,
            c,
            b,
            hop: 0,
            parent: NONE,
        };
        // Leaving at `t - 1` until 5 is later than leaving at `t - 2`, but not than leaving at 8
        let kept = [reach(0, 20, 2, INF)];
        assert_eq!(later(&reach(0, 20, 1, 5), &kept), vec![(0, 6)]);
        assert_eq!(later(&reach(0, 20, 1, 8), &kept), vec![(0, 9)]);
        assert_eq!(later(&reach(0, 20, 3, INF), &kept), vec![]);
        assert_eq!(later(&reach(0, 20, 2, INF), &kept), vec![]);
        assert_eq!(later(&reach(21, 30, 3, INF), &kept), vec![(21, 30)]);
        assert_eq!(cut(vec![(0, 9)], 3, 5), vec![(0, 2), (6, 9)]);
        assert_eq!(cut(vec![(0, INF)], 3, INF), vec![(0, 2)]);
    }
}
