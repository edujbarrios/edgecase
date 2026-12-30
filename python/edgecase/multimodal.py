"""Build a graph of images and texts from their embeddings in a shared space."""

import math
import os
from numbers import Integral, Real
from typing import Any, Union

from edgecase._arguments import check_module
from edgecase.graph import Graph
from edgecase.steps import KIND_BUILD_NODES

__all__ = ["from_multimodal"]

# The kinds of similarity edge, and their `rel`
_RELS = {"image": "IMAGE_SIMILARITY", "text": "TEXT_SIMILARITY", "cross": "CROSS_MODAL_SIMILARITY"}


def _records(values: Any, name: str, paths: bool) -> list[str]:
    """The records of `images=` or `texts=`, as strings."""
    if isinstance(values, (str, bytes, os.PathLike)) or not hasattr(values, "__iter__"):
        raise TypeError(f"{name}= must be a list; got {type(values).__name__}")
    records = []
    for i, value in enumerate(values):
        if paths and isinstance(value, os.PathLike):
            value = os.fspath(value)
        if not isinstance(value, str):
            what = "a path or a URL" if paths else "a string"
            raise TypeError(f"{name}[{i}] must be {what}; got {type(value).__name__}")
        if not value.strip():
            raise ValueError(f"{name}[{i}] is empty")
        records.append(value)
    return records


def _embeddings(values: Any, count: int, name: str) -> Any:
    """`values` as a float32 matrix of `count` rows, each finite and not all zeros."""
    import numpy as np

    if count == 0 and len(values) == 0:
        return np.empty((0, 0), dtype=np.float32)
    try:
        matrix = np.asarray(values, dtype=np.float32)
    except (TypeError, ValueError):
        raise TypeError(f"{name}= must be a matrix of numbers, a row for each record") from None
    if matrix.ndim != 2 or matrix.shape[0] != count or matrix.shape[1] == 0:
        raise ValueError(
            f"{name}= must have a row for each of the {count} records; got shape {matrix.shape}"
        )
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name}= must hold finite numbers")
    zeros = np.flatnonzero(~matrix.any(axis=1))
    if len(zeros):
        raise ValueError(f"row {zeros[0]} of {name}= is all zeros, so it has no direction")
    return matrix


def _caption_pairs(pairs: Any, image_count: int, text_count: int) -> list[tuple[int, int]]:
    """The `(image, text)` index pairs of `caption_pairs=`, each once, sorted."""
    found = set()
    for n, pair in enumerate(pairs):
        try:
            image, text = pair
        except (TypeError, ValueError):
            raise TypeError(
                f"caption_pairs= must be (image index, text index) pairs; item {n} is {pair!r}"
            ) from None
        for index, count in ((image, image_count), (text, text_count)):
            if isinstance(index, bool) or not isinstance(index, Integral):
                raise TypeError(f"caption_pairs= holds integer indexes; item {n} is {pair!r}")
            if not 0 <= index < count:
                raise ValueError(
                    f"caption_pairs= item {n}, {pair!r}, is out of range for {image_count} "
                    f"images and {text_count} texts"
                )
        found.add((int(image), int(text)))
    return sorted(found)


def _by_kind(value: Any, default: Any, name: str, check) -> dict[str, Any]:
    """`k=` or `threshold=` as a value for each kind of edge, checked by `check`."""
    if isinstance(value, dict):
        unknown = [key for key in value if key not in _RELS]
        if unknown:
            raise ValueError(
                f"{name}= takes the keys 'image', 'text' and 'cross'; got {unknown[0]!r}"
            )
        values = {kind: value.get(kind, default) for kind in _RELS}
    else:
        values = dict.fromkeys(_RELS, value)
    for given in values.values():
        check(given)
    return values


def _check_k(k: Any) -> None:
    if isinstance(k, bool) or not isinstance(k, Integral) or k < 0:
        raise ValueError(f"k= must be a non-negative integer, or a dict of them; got {k!r}")


def _check_threshold(threshold: Any) -> None:
    if isinstance(threshold, bool) or not isinstance(threshold, Real):
        raise TypeError(f"threshold= must be a number, or a dict of them; got {threshold!r}")
    if not (math.isfinite(threshold) and -1 <= threshold <= 1):
        raise ValueError(f"threshold= must be from -1 to 1; got {threshold!r}")


def _shown(value: Any) -> str:
    """How an argument shows in the step's code: short values as written, others by type."""
    text = repr(value)
    return text if len(text) <= 60 else f"<{type(value).__name__}>"


def from_multimodal(
    images: list[Union[str, os.PathLike]],
    texts: list[str],
    image_embeddings: Any,
    text_embeddings: Any,
    caption_pairs: list[tuple[int, int]] = (),
    k: Union[int, dict[str, int]] = 5,
    threshold: Union[float, dict[str, float]] = 0.0,
) -> Graph:
    """
    Create a graph of images and texts from their embeddings in a shared space.

    ![Images and texts](../assets/graphs/from-multimodal.light.svg){.lightbox fig-alt="Before: a table of five records, each with a two-number embedding: three images, marley.jpg, spirit.jpg and ball.jpg, and two texts, Marley's Ghost and Fezziwig's Ball. After from_multimodal() with k equal to 1, a threshold of 0.8 and two known captions, the three images in a row above the two texts, which are in a second color. The two ghost pictures are joined by an image similarity of 0.92. In the accent color, the cross-modal edges join each record to its nearest of the other kind: both ghost pictures to Marley's Ghost, at 0.98, and the ball to Fezziwig's Ball, at 0.98. Each known caption is a HAS_CAPTION edge, labeled caption, bowed beside the cross-modal edge between the same picture and text." width="100%"}

    A multimodal embedding model such as CLIP or SigLIP places images and texts in one space,
    where an image is near the texts that describe it, and near images like it.
    `from_multimodal()` makes a graph of a collection of both: a node for each image and each
    text, holding its embedding, joined to the records most like it, and to its caption where
    the caption is known. The embeddings are made beforehand, by any model; no image is opened
    and no model is run.

    Each image is a node labeled `image:0`, `image:1` and so on, of type `"image"`, with the
    path or URL in `image_uri`, and each text a node labeled `text:0` and so on, of type
    `"text"`, with the text in `text`. Both have the record's place in its list in
    `record_index` and the embedding in `embedding`, so `Graph.vector_search()` can search them
    afterwards. Each record is a node, even if two hold the same value.

    The records are joined by cosine similarity, as by `Graph.add_knn_edges()`, in three
    kinds, each with its own `rel`:

    - `IMAGE_SIMILARITY`: each image to its `k` nearest images
    - `TEXT_SIMILARITY`: each text to its `k` nearest texts
    - `CROSS_MODAL_SIMILARITY`: each image to its `k` nearest texts, and each text to its `k`
      nearest images

    Two records are joined when either is among the `k` nearest of the other, with the
    similarity as the edge's weight, so a record can have more than `k` edges of a kind. Kept
    apart, the kinds can have their own `k=` and `threshold=`, which matters: models of this
    sort keep the two modalities apart in the space, so an image and its caption are often
    less alike than two images of different things. A known caption, from `caption_pairs=`,
    is a `HAS_CAPTION` edge of weight 1, whether or not the two are also near each other. The
    graph is undirected and weighted, and it's made in a single step in the step log (see
    `Graph.steps`).

    Parameters
    ----------
    images
        The images' paths (strings or `pathlib.Path`s) or URLs, in the order of the rows of
        `image_embeddings=`.
    texts
        The texts, such as captions, in the order of the rows of `text_embeddings=`.
    image_embeddings
        The images' embeddings, as a matrix (a NumPy array, or a list of rows) with a row for
        each image.
    text_embeddings
        The texts' embeddings, a row for each text, from the same model, so as long as the
        images' rows.
    caption_pairs
        The known captions, as `(image index, text index)` pairs, counting from 0. A pair
        given twice is one edge. Default is none.
    k
        How many of its nearest records each record is joined to, at least: a number for
        every kind, or a dict with any of the keys `"image"`, `"text"` and `"cross"`, where a
        kind left out takes `5`. `0` joins none of that kind. Default is `5`.
    threshold
        The lowest cosine similarity, from -1 to 1, for two records to be joined: a number for
        every kind, or a dict like `k=`'s, where a kind left out takes `0.0`. Default is
        `0.0`.

    Returns
    -------
    Graph
        A new undirected, weighted graph, with the images and texts as nodes.

    Raises
    ------
    TypeError
        If `images=` or `texts=` isn't a list of strings (or paths, for images), an embedding
        matrix isn't numbers, a caption pair isn't two integers, or a threshold isn't a number.
    ValueError
        If a record is empty, an embedding matrix doesn't have a row for each record, holds a
        row of zeros or a value that isn't finite, the images' and texts' rows differ in
        length, a caption pair is out of range, a `k` isn't a non-negative integer, a threshold
        isn't from -1 to 1, or a dict has a key other than the three.

    See Also
    --------
    Graph.add_knn_edges : Join each node to the nodes whose vectors are nearest its own.
    Graph.vector_search : Find the nodes whose vectors are nearest a query.
    Graph.set_node_vectors : Give nodes vectors, such as embeddings of their descriptions.

    Notes
    -----
    The nearest records are found exactly, so the time grows with the square of the number of
    records, as for `Graph.add_knn_edges()`. A similarity is the model's, not a fact about the
    records: an edge says the model placed them near each other.

    Examples
    --------
    Four of John Leech's illustrations for *A Christmas Carol*, their captions, and one more
    text with no picture. The embeddings are made up, with four values: how much a record is
    about ghosts, about festivity and about dread, and a last value that sets the images apart
    from the texts, as a real model's embeddings do:

    ```{python}
    import edgecase as ec

    images = [
        "marleys-ghost.jpg",
        "fezziwigs-ball.jpg",
        "the-last-of-the-spirits.jpg",
        "scrooges-third-visitor.jpg",
    ]
    texts = [
        "Marley's Ghost",
        "Mr. Fezziwig's Ball",
        "The Last of the Spirits",
        "Scrooge's Third Visitor",
        "Scrooge and Bob Cratchit share a bowl of smoking bishop",
    ]
    image_embeddings = [
        [0.8, 0.0, 0.5, 0.6],
        [0.0, 0.9, 0.1, 0.6],
        [0.7, 0.0, 0.8, 0.6],
        [0.6, 0.7, 0.0, 0.6],
    ]
    text_embeddings = [
        [0.9, 0.0, 0.4, -0.3],
        [0.1, 0.9, 0.0, -0.3],
        [0.6, 0.1, 0.9, -0.3],
        [0.7, 0.6, 0.1, -0.3],
        [0.0, 0.7, 0.3, -0.3],
    ]

    leech = ec.from_multimodal(
        images,
        texts,
        image_embeddings,
        text_embeddings,
        caption_pairs=[(0, 0), (1, 1), (2, 2), (3, 3)],
        k=1,
    )
    leech.get_node_df().drop("embedding")
    ```

    With `k=1`, each record is joined to its nearest of each kind. Each image's nearest text
    is its own caption, and the text with no picture is joined to the ball at Fezziwig's:

    ```{python}
    leech.get_edge_df(labels=True)
    ```

    A threshold for the cross-modal edges alone keeps only the closest of them. At 0.6, the
    captions keep their images, and the text with no picture has none:

    ```{python}
    leech = ec.from_multimodal(
        images,
        texts,
        image_embeddings,
        text_embeddings,
        caption_pairs=[(0, 0), (1, 1), (2, 2), (3, 3)],
        k=1,
        threshold={"cross": 0.6},
    )
    leech.plot(color_by="type", label_by="label", edge_label_by="rel", seed=2)
    ```
    """
    ks = _by_kind(k, 5, "k", _check_k)
    thresholds = _by_kind(threshold, 0.0, "threshold", _check_threshold)
    images = _records(images, "images", paths=True)
    texts = _records(texts, "texts", paths=False)
    image_matrix = _embeddings(image_embeddings, len(images), "image_embeddings")
    text_matrix = _embeddings(text_embeddings, len(texts), "text_embeddings")
    if images and texts and image_matrix.shape[1] != text_matrix.shape[1]:
        raise ValueError(
            f"the images' and texts' embeddings must be as long as each other; got "
            f"{image_matrix.shape[1]} and {text_matrix.shape[1]} values"
        )
    pairs = _caption_pairs(caption_pairs, len(images), len(texts))

    args = [_shown(images), _shown(texts), _shown(image_embeddings), _shown(text_embeddings)]
    if pairs:
        args.append(f"caption_pairs={_shown(caption_pairs)}")
    if k != 5:
        args.append(f"k={k!r}")
    if threshold != 0.0:
        args.append(f"threshold={threshold!r}")
    graph = Graph(directed=False, weighted=True)
    with graph._compound(
        "from_multimodal", f"from_multimodal({', '.join(args)})", KIND_BUILD_NODES
    ):
        image_labels = [f"image:{i}" for i in range(len(images))]
        text_labels = [f"text:{i}" for i in range(len(texts))]
        if images:
            graph.add_nodes(
                [
                    (label, {"image_uri": uri, "record_index": i})
                    for i, (label, uri) in enumerate(zip(image_labels, images))
                ],
                type="image",
            )
            graph.set_node_vectors("embedding", image_matrix, nodes=image_labels)
        if texts:
            graph.add_nodes(
                [
                    (label, {"text": text, "record_index": i})
                    for i, (label, text) in enumerate(zip(text_labels, texts))
                ],
                type="text",
            )
            graph.set_node_vectors("embedding", text_matrix, nodes=text_labels)

        scopes = {
            "image": ({"types": "image"}, len(images) > 1),
            "text": ({"types": "text"}, len(texts) > 1),
            "cross": ({"between": ("image", "text")}, bool(images and texts)),
        }
        for kind, (scope, any_pairs) in scopes.items():
            if ks[kind] and any_pairs:
                graph.add_knn_edges(
                    "embedding",
                    k=int(ks[kind]),
                    threshold=float(thresholds[kind]),
                    rel=_RELS[kind],
                    **scope,
                )
        if pairs:
            graph.add_edges(
                [(image_labels[i], text_labels[j]) for i, j in pairs],
                rel="HAS_CAPTION",
                weight=1.0,
            )
    return graph


check_module(__name__)
