//! What syncing a graph to a table of current state needs from the graph: its edges' state in
//! one pass, the attributes and gaps to put back when a sync is undone, times as keys, and the
//! spans of the nodes' lifetimes.
//!
//! The planning and the writes are in Python (`edgecase._sync`); a node's gaps are the one part
//! of its lifetime that isn't in its attributes, so they're read and written here.

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::{key_value, spans, Scan, TimeKind};
use crate::graph::Graph;

/// Edge IDs, sources, targets, start and end keys, and the values of some attributes
pub(crate) type EdgeState = (
    Vec<u64>,
    Vec<u64>,
    Vec<u64>,
    Vec<Option<i64>>,
    Vec<Option<i64>>,
    Vec<Vec<PyObject>>,
);

/// Node IDs, start and end keys, and gaps
pub(crate) type NodeKeys = (
    Vec<u64>,
    Vec<Option<i64>>,
    Vec<Option<i64>>,
    Vec<Vec<(i64, i64)>>,
);

/// Node IDs, the starts and ends of their spans, and whether each start is inferred
pub(crate) type NodeSpans = (Vec<u64>, Vec<PyObject>, Vec<PyObject>, Vec<bool>);

impl Graph {
    /// Every edge, in the order they're stored, with its time as keys (`None`s if it's
    /// untimed or the graph has no time) and the values of the attributes `names` (`"weight"`
    /// for its weight, `None` where it has none)
    pub(crate) fn edge_state(&self, py: Python<'_>, names: &[String]) -> PyResult<EdgeState> {
        let n = self.edges.len();
        let mut out: EdgeState = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            names.iter().map(|_| Vec::with_capacity(n)).collect(),
        );
        for edge in &self.edges {
            out.0.push(edge.id);
            out.1.push(edge.source);
            out.2.push(edge.target);
            out.3.push(edge.time.as_ref().and_then(|t| t.start));
            out.4.push(edge.time.as_ref().and_then(|t| t.end));
            let attrs = edge.attributes.as_ref().map(|a| a.bind(py));
            for (name, column) in names.iter().zip(&mut out.5) {
                let value = match (name.as_str(), attrs) {
                    ("weight", _) => edge.weight.into_pyobject(py)?.into_any().unbind(),
                    (_, Some(attrs)) => match attrs.get_item(name)? {
                        Some(value) => value.unbind(),
                        None => py.None(),
                    },
                    (_, None) => py.None(),
                };
                column.push(value);
            }
        }
        Ok(out)
    }

    /// Copies of the attribute dicts of the edges with these IDs, with their weights
    #[allow(clippy::type_complexity)]
    pub(crate) fn edge_attr_dicts<'py>(
        &self,
        py: Python<'py>,
        ids: &[u64],
    ) -> PyResult<Vec<(Option<Bound<'py, PyDict>>, Option<f64>)>> {
        let mut out = Vec::with_capacity(ids.len());
        for &id in ids {
            let position = self.edge_position(id).ok_or_else(|| {
                pyo3::exceptions::PyKeyError::new_err(format!("Edge with ID {id} does not exist"))
            })?;
            let edge = &self.edges[position];
            let attrs = edge
                .attributes
                .as_ref()
                .map(|a| a.bind(py).copy())
                .transpose()?;
            out.push((attrs, edge.weight));
        }
        Ok(out)
    }

    /// Copies of the attribute dicts of the nodes with these IDs, with their gaps
    #[allow(clippy::type_complexity)]
    pub(crate) fn node_attr_dicts<'py>(
        &self,
        py: Python<'py>,
        ids: &[u64],
    ) -> PyResult<Vec<(Option<Bound<'py, PyDict>>, Vec<(i64, i64)>)>> {
        let mut out = Vec::with_capacity(ids.len());
        for &id in ids {
            let node = self.nodes.get(&id).ok_or_else(|| {
                pyo3::exceptions::PyKeyError::new_err(format!("Node '{id}' does not exist"))
            })?;
            let attrs = node
                .attributes
                .as_ref()
                .map(|a| a.bind(py).copy())
                .transpose()?;
            out.push((attrs, self.gaps(id, false)));
        }
        Ok(out)
    }

    /// The keys of `values`, times of the graph's type (`None` for `None`), as a start is
    /// stored; `what` names them in an error
    pub(crate) fn time_keys(
        &self,
        py: Python<'_>,
        values: Vec<Bound<'_, PyAny>>,
        what: &str,
    ) -> PyResult<Vec<Option<i64>>> {
        let config = self.configured()?;
        let mut scan = Scan::for_config(py, config);
        let mut keys = Vec::with_capacity(values.len());
        for value in &values {
            if value.is_none() {
                keys.push(None);
                continue;
            }
            let read = scan.read(value, what, "time")?;
            if config.kind == TimeKind::Int && scan.kind() == Some(TimeKind::Float) {
                return Err(PyTypeError::new_err(format!(
                    "{what} is {}, a float that isn't a whole number, while the graph's times \
                     are integers",
                    value.repr()?
                )));
            }
            keys.push(Some(read.key(config.kind)));
        }
        Ok(keys)
    }

    /// Every node's declared lifetime as keys, with its gaps, in ID order
    pub(crate) fn node_time_keys(&self) -> PyResult<NodeKeys> {
        self.configured()?;
        let mut ids: Vec<u64> = self.nodes.keys().copied().collect();
        ids.sort_unstable();
        let mut out: NodeKeys = Default::default();
        for id in ids {
            let time = self.nodes[&id].time.as_ref();
            out.0.push(id);
            out.1.push(time.and_then(|t| t.start));
            out.2.push(time.and_then(|t| t.end));
            out.3.push(time.map(|t| t.gaps.clone()).unwrap_or_default());
        }
        Ok(out)
    }

    /// Give nodes the gaps listed (keys of the graph's type, sorted, inside their lifetimes),
    /// with no check of their edges
    pub(crate) fn set_node_gaps(&mut self, gaps: Vec<(u64, Vec<(i64, i64)>)>) {
        for (id, gaps) in gaps {
            if let Some(time) = self.nodes.get_mut(&id).and_then(|n| n.time.as_mut()) {
                time.gaps = gaps;
            }
        }
    }

    /// The spans of the nodes' lifetimes, one row for each (a node with gaps has several), in
    /// ID order, as `key_value()` gives them, with whether each start is inferred (from the
    /// node's first edge, or the beginning) rather than declared
    pub(crate) fn node_spans(&self, py: Python<'_>) -> PyResult<NodeSpans> {
        let kind = self.configured()?.kind;
        let mut out: NodeSpans = Default::default();
        for (id, start, end) in self.lifetimes(py)? {
            let time = self.nodes[&id].time.as_ref();
            let declared = time.is_some_and(|t| t.start.is_some());
            let gaps = time.map_or(&[][..], |t| &t.gaps);
            for (i, (s, e)) in spans(start, end, gaps).into_iter().enumerate() {
                out.0.push(id);
                out.1.push(key_value(py, kind, s)?);
                out.2.push(key_value(py, kind, e)?);
                out.3.push(i == 0 && !declared);
            }
        }
        Ok(out)
    }
}
