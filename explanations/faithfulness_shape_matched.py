import numpy as np

from explanations.faithfulness import (
    RANDOM_REPEATS,
    masked_class_probability,
    segment_masks,
)


def run_lengths(segments):
    """
    Lengths of the maximal runs of consecutive indices in a set of
    segment indices, in position order.
    """

    segments = np.sort(np.asarray(segments))
    if len(segments) == 0:
        return np.array([], dtype=int)
    breaks = np.flatnonzero(np.diff(segments) > 1)
    ends = np.append(breaks, len(segments) - 1)
    starts = np.insert(breaks + 1, 0, 0)
    return ends - starts + 1


def shape_matched_segments(lengths, segment_count, rng):
    """
    One random placement of runs with the given lengths on a grid of
    segment_count segments, non-adjacent, uniform over placements
    (for a uniformly random run order).
    """

    lengths = rng.permutation(lengths)
    runs = len(lengths)
    spare = segment_count - int(lengths.sum()) - (runs - 1)

    bars = np.sort(rng.choice(spare + runs, size=runs, replace=False))
    gaps = np.diff(np.concatenate([[-1], bars, [spare + runs]])) - 1

    segments = []
    position = gaps[0]
    for i, length in enumerate(lengths):
        segments.extend(range(position, position + length))
        position += length + 1 + gaps[i + 1]
    return np.array(segments)


def faithfulness_shape_matched(
    setup, sample_index, values, segment_size, fractions, seed=0
):
    """
    Deletion / insertion scores against the shape-matched random
    baseline, for one explanation. Same inputs as
    faithfulness.faithfulness(); one dict per fraction, with the
    top set's run structure.
    """

    x = setup["X_test_shap"][sample_index]
    sequence_length = x.shape[0]
    segment_of_timestep = np.arange(sequence_length) // segment_size
    segment_count = sequence_length // segment_size

    class_index = int(np.argmax(setup["predict"](x.reshape(1, -1))[0]))
    full = masked_class_probability(
        setup, x, np.ones(sequence_length, bool), class_index
    )[0]
    empty = masked_class_probability(
        setup, x, np.zeros(sequence_length, bool), class_index
    )[0]

    order = np.argsort(-np.asarray(values), kind="stable")
    rng = np.random.default_rng(seed)

    rows = []
    for fraction in fractions:
        k = int(round(fraction * segment_count))
        top = order[:k]
        lengths = run_lengths(top)
        random_sets = [
            shape_matched_segments(lengths, segment_count, rng)
            for _ in range(RANDOM_REPEATS)
        ]

        top_mask = segment_masks(segment_of_timestep, [top])
        random_masks = segment_masks(segment_of_timestep, random_sets)

        deleted_top = masked_class_probability(setup, x, ~top_mask, class_index)[0]
        deleted_random = masked_class_probability(setup, x, ~random_masks, class_index)
        inserted_top = masked_class_probability(setup, x, top_mask, class_index)[0]
        inserted_random = masked_class_probability(setup, x, random_masks, class_index)

        deletion = full - deleted_top
        deletion_random = float(np.mean(full - deleted_random))
        insertion = inserted_top - empty
        insertion_random = float(np.mean(inserted_random - empty))

        rows.append({
            "fraction": fraction,
            "segments_removed": k,
            "top_runs": len(lengths),
            "top_run_lengths": " ".join(map(str, lengths)),
            "f_full": float(full),
            "f_empty": float(empty),
            "deletion": float(deletion),
            "deletion_random_shape": deletion_random,
            "deletion_gap_shape": float(deletion - deletion_random),
            "insertion": float(insertion),
            "insertion_random_shape": insertion_random,
            "insertion_gap_shape": float(insertion - insertion_random),
        })
    return rows
