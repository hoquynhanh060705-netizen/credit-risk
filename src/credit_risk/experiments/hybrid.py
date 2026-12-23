"""Honest two-stage hybrid: disjoint encoder/head labels, fixed embedding basis."""
import numpy as np
import torch

from credit_risk.experiments.previous_set_data import packed_batch


def check_ids(ids):
    ids = np.asarray(ids)
    if ids.ndim != 1 or any(x is None for x in ids) or len(np.unique(ids)) != len(ids):
        raise ValueError('Missing or duplicated case_id')
    if np.issubdtype(ids.dtype, np.number) and not np.isfinite(ids).all():
        raise ValueError('Missing case_id')
    return ids


def check_isolation(encoder_ids, head_ids, validation_ids):
    groups = [check_ids(x) for x in (encoder_ids, head_ids, validation_ids)]
    if any(not len(x) for x in groups):
        raise ValueError('Empty partition')
    for i in range(3):
        for j in range(i):
            if np.intersect1d(groups[i], groups[j]).size:
                raise ValueError('Encoder/head/validation label partitions overlap')


def combine(features, feature_ids, embeddings, embedding_ids):
    left, right = check_ids(feature_ids), check_ids(embedding_ids)
    if not np.array_equal(left, right):
        raise ValueError('Feature/embedding case_id order differs')
    if features.ndim != 2 or embeddings.shape != (len(left), 66) or len(features) != len(left):
        raise ValueError('Invalid feature or embedding dimensions')
    if not np.isfinite(embeddings).all():
        raise ValueError('Nonfinite embeddings')
    return np.concatenate((features, embeddings), axis=1)


def extract_embeddings(model, data, indices, batch_size=512):
    """Capture the existing 66-dimensional pooled vector before the NB15 head."""
    indices = np.asarray(indices, dtype=np.int64)
    result = np.empty((len(indices), 66), dtype=np.float32)
    model.eval()
    captured = []
    handle = model.head.register_forward_pre_hook(lambda _module, args: captured.append(args[0]))
    try:
        with torch.inference_mode():
            for start in range(0, len(indices), batch_size):
                chosen = indices[start:start+batch_size]
                values = packed_batch(data, chosen)
                model(*(torch.from_numpy(x) for x in values))
                result[start:start+len(chosen)] = captured.pop().cpu().numpy()
    finally:
        handle.remove()
    if not np.isfinite(result).all():
        raise ValueError('Invalid embedding inference')
    return result


def require_development_split(split):
    if split not in ('train', 'validation'):
        raise ValueError('NB17 development allows TRAIN/VALIDATION only')
