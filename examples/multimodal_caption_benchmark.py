"""Evaluate injected caption mismatches with CLIP and multimodal graph neighborhoods.

Run with --source synthetic --backend numpy for a dependency-light reference experiment;
--source flickr8k --backend edgecase exercises the real model and the proposed API.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np


def normalize(values):
    values = np.asarray(values, dtype=np.float64)
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def synthetic_samples(count, seed):
    """Make clustered image/text pairs with independent noise; not actual CLIP embeddings."""
    rng = np.random.default_rng(seed)
    dimension, clusters = 64, 8
    centers = normalize(rng.normal(size=(clusters, dimension)))
    latent = centers[np.arange(count) % clusters] + rng.normal(0, 0.1, (count, dimension))
    iv = normalize(latent + rng.normal(0, 0.12, latent.shape))
    tv = normalize(latent + rng.normal(0, 0.18, latent.shape))
    return [f"synthetic:{i}" for i in range(count)], [f"caption {i}" for i in range(count)], iv, tv


def flickr8k_samples(count, batch_size, model_id, dataset_revision, model_revision):
    """Stream real image-caption pairs and encode them with the same CLIP checkpoint."""
    import torch
    from datasets import load_dataset
    from transformers import CLIPModel, CLIPProcessor

    dataset = load_dataset("jxie/flickr8k", split="test", streaming=True, revision=dataset_revision)
    rows = list(dataset.take(count))
    if len(rows) < count:
        raise ValueError(f"Only {len(rows)} rows available; requested {count}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = CLIPProcessor.from_pretrained(model_id, revision=model_revision)
    model = CLIPModel.from_pretrained(model_id, revision=model_revision).to(device).eval()
    iv, tv = [], []
    texts = [row["caption_0"] for row in rows]
    for start in range(0, count, batch_size):
        batch = rows[start : start + batch_size]
        inputs = processor(
            images=[row["image"].convert("RGB") for row in batch],
            text=texts[start : start + batch_size],
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            result = model(**inputs)
        iv.append(result.image_embeds.cpu().numpy())
        tv.append(result.text_embeds.cpu().numpy())
    return (
        [f"flickr8k:test:{i}" for i in range(count)],
        texts,
        normalize(np.concatenate(iv)),
        normalize(np.concatenate(tv)),
    )


def inject_mismatches(count, fraction, seed):
    """Rotate a random subset's captions so every selected index changes, preserving counts."""
    size = int(round(count * fraction))
    if not 2 <= size < count:
        raise ValueError("Choose count and fraction so at least two but not all captions change")
    selected = np.random.default_rng(seed).permutation(count)[:size]
    assignment = np.arange(count)
    assignment[selected] = np.roll(selected, 1)
    return assignment, assignment != np.arange(count)


def numpy_neighbors(embeddings, k, threshold):
    """Independent exact undirected k-NN reference, for one modality only."""
    similarities = normalize(embeddings) @ normalize(embeddings).T
    np.fill_diagonal(similarities, -np.inf)
    edges = {}
    for i, row in enumerate(similarities):
        for j in np.argsort(-row, kind="stable")[:k]:
            if row[j] >= threshold:
                edges[tuple(sorted((i, int(j))))] = float(row[j])
    return edges


def edgecase_neighbors(images, texts, iv, tv, assignment, k, threshold):
    """Build the actual EdgeCase graph, then read the same-modality edge layers."""
    import edgecase as ec

    graph = ec.from_multimodal(
        images, texts, iv, tv,
        caption_pairs=[(i, int(j)) for i, j in enumerate(assignment)],
        k=k, threshold=threshold,
    )
    nodes = {
        row["id"]: row["record_index"]
        for row in graph.get_node_df().iter_rows(named=True)
    }
    image_edges, text_edges = {}, {}
    for row in graph.get_edge_df().iter_rows(named=True):
        if row["rel"] not in ("IMAGE_SIMILARITY", "TEXT_SIMILARITY"):
            continue
        pair = tuple(sorted((nodes[row["source"]], nodes[row["target"]])))
        dest = image_edges if row["rel"] == "IMAGE_SIMILARITY" else text_edges
        dest[pair] = float(row["weight"])
    return image_edges, text_edges, graph


def graph_risk(iv, tv, assignment, image_edges, text_edges, graph_weight):
    """Use visual neighbors' caption-neighborhood agreement, in addition to pair cosine."""
    direct = 1 - np.einsum("ij,ij->i", iv, tv[assignment])
    support, total = np.zeros(len(iv)), np.zeros(len(iv))
    for (i, j), weight in image_edges.items():
        caption_pair = tuple(sorted((int(assignment[i]), int(assignment[j]))))
        agreement = float(caption_pair in text_edges)
        support[i] += weight * agreement
        support[j] += weight * agreement
        total[i] += weight
        total[j] += weight
    # Without positive-weight visual edges there is no neighborhood evidence. Fall back
    # to the individual score rather than treating an isolated node as an error.
    disagreement = np.divide(total - support, total, out=np.zeros_like(total), where=total > 0)
    return direct, direct + graph_weight * disagreement, int(np.count_nonzero(total))


def metrics(scores, truth):
    """Average precision (tie-grouped) and precision/recall at an oracle review budget."""
    order = np.argsort(-scores, kind="stable")
    ranked_truth, ranked_scores = truth[order], scores[order]
    positives = int(truth.sum())
    if not 0 < positives < len(truth):
        raise ValueError("Metrics require positive and negative examples")
    cumulative = np.cumsum(ranked_truth)
    ends = np.flatnonzero(np.r_[ranked_scores[1:] != ranked_scores[:-1], True])
    precision = cumulative[ends] / (ends + 1)
    recall = cumulative[ends] / positives
    ap = np.sum(precision * np.diff(np.r_[0.0, recall]))
    found = int(cumulative[positives - 1])
    return {"average_precision": float(ap), "precision_at_budget": found / positives,
            "recall_at_budget": found / positives, "true_positives_at_budget": found}


def run(args):
    if args.count < 3 or args.k < 1 or args.batch_size < 1:
        raise ValueError("count >= 3, k >= 1 and batch_size >= 1 are required")
    if not 0 <= args.threshold <= 1 or not np.isfinite(args.graph_weight) or args.graph_weight < 0:
        raise ValueError("threshold must be in [0, 1] and graph weight nonnegative")
    if args.plot and args.backend != "edgecase":
        raise ValueError("--plot requires the edgecase backend")

    if args.source == "synthetic":
        images, texts, iv, tv = synthetic_samples(args.count, args.seed)
    else:
        images, texts, iv, tv = flickr8k_samples(
            args.count, args.batch_size, args.model,
            args.dataset_revision, args.model_revision,
        )
    assignment, truth = inject_mismatches(args.count, args.corruption, args.seed + 1)
    started = perf_counter()
    if args.backend == "edgecase":
        image_edges, text_edges, graph = edgecase_neighbors(
            images, texts, iv, tv, assignment, args.k, args.threshold
        )
        total_edges = graph.get_edge_df().height
    else:
        image_edges = numpy_neighbors(iv, args.k, args.threshold)
        text_edges = numpy_neighbors(tv, args.k, args.threshold)
        total_edges = None  # The reference does not construct cross-modal or caption edges.
    construction_seconds = perf_counter() - started
    if args.plot:
        graph.plot(color_by="type", edge_color_by="rel", curved_edges=True, seed=args.seed, output=args.plot)
    direct, combined, covered = graph_risk(
        iv, tv, assignment, image_edges, text_edges, args.graph_weight
    )
    return {
        "source": args.source, "backend": args.backend,
        "model": args.model if args.source == "flickr8k" else None,
        "dataset_revision": args.dataset_revision if args.source == "flickr8k" else None,
        "model_revision": args.model_revision if args.source == "flickr8k" else None,
        "samples": args.count, "seed": args.seed, "k": args.k,
        "threshold": args.threshold, "graph_weight": args.graph_weight,
        "injected_mismatches": int(truth.sum()), "review_budget": int(truth.sum()),
        "image_similarity_edges": len(image_edges), "text_similarity_edges": len(text_edges),
        "total_edgecase_edges": total_edges, "images_with_neighbor_evidence": covered,
        "construction_seconds": construction_seconds,
        "cosine_baseline": metrics(direct, truth),
        "graph_augmented": metrics(combined, truth),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["synthetic", "flickr8k"], default="flickr8k")
    parser.add_argument("--backend", choices=["edgecase", "numpy"], default="edgecase")
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--dataset-revision", default="main")
    parser.add_argument("--model-revision", default="main")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.1)
    parser.add_argument("--corruption", type=float, default=0.2)
    parser.add_argument("--graph-weight", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plot", help="Optional SVG path (EdgeCase backend only)")
    parser.add_argument("--output", type=Path, help="Optional JSON results path")
    args = parser.parse_args()
    result = json.dumps(run(args), indent=2, allow_nan=False)
    print(result)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
