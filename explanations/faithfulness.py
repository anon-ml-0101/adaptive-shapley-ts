import numpy as np


RANDOM_REPEATS = 50


def masked_class_probability(setup, x, keep_masks, class_index):
    """
    Mean over background rows of the predicted-class probability,
    for each boolean keep mask (True = timestep keeps x's value).
    """

    background = setup["background"]
    keep_masks = np.atleast_2d(keep_masks)

    rows = np.where(
        keep_masks[:, None, :],
        x[None, None, :],
        background[None, :, :]
    )
    probabilities = setup["predict"](rows.reshape(-1, x.shape[0]))
    return probabilities[:, class_index].reshape(len(keep_masks), -1).mean(axis=1)


def segment_masks(segment_of_timestep, segments):
    """
    Boolean masks (one per row of segments) marking the timesteps
    that belong to the given segment indices.
    """

    return np.stack([np.isin(segment_of_timestep, s) for s in segments])


def faithfulness(setup, sample_index, values, segment_size, fractions, seed=0):
    """
    Deletion / insertion scores and random baselines for one
    explanation.

    values: attribution per segment (length sequence_length /
        segment_size), for the predicted class.
    Returns a list of dicts, one per fraction.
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
        random_sets = [
            rng.choice(segment_count, size=k, replace=False)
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
            "f_full": float(full),
            "f_empty": float(empty),
            "deletion": float(deletion),
            "deletion_random": deletion_random,
            "deletion_gap": float(deletion - deletion_random),
            "insertion": float(insertion),
            "insertion_random": insertion_random,
            "insertion_gap": float(insertion - insertion_random),
        })
    return rows
