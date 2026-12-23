"""OOF coverage and resumable training with a target-isolated encoder API."""
import hashlib
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

from credit_risk.experiments.hybrid import check_ids
from credit_risk.experiments.previous_set_model import seed_everything, make_model, batch_logits


def array_hash(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def make_folds(case_ids, target, seed, n_splits=5):
    ids = check_ids(case_ids)
    target = np.asarray(target)
    if target.shape != (len(ids),) or not np.isin(target, [0, 1]).all():
        raise ValueError('Invalid TRAIN targets')
    assignment = np.full(len(ids), -1, dtype=np.int8)
    for k, (fit, holdout) in enumerate(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(ids, target)):
        if np.intersect1d(ids[fit], ids[holdout]).size or np.any(assignment[holdout] != -1):
            raise ValueError('Fold overlap')
        assignment[holdout] = k
    if np.any(assignment < 0):
        raise ValueError('Missing OOF row')
    return assignment


def place_oof(matrix, coverage, indices, embedding):
    indices = np.asarray(indices, dtype=np.int64)
    if matrix.shape != (len(coverage), 66) or embedding.shape != (len(indices), 66):
        raise ValueError('OOF dimensions')
    if len(np.unique(indices)) != len(indices) or (indices < 0).any() or (indices >= len(coverage)).any():
        raise ValueError('Duplicate or invalid OOF indices')
    if np.any(coverage[indices] != 0) or not np.isfinite(embedding).all():
        raise ValueError('Duplicate OOF row or nonfinite embedding')
    matrix[indices] = embedding
    coverage[indices] = 1


def finish_oof(matrix, coverage):
    if matrix.shape != (len(coverage), 66) or not np.all(coverage == 1) or not np.isfinite(matrix).all():
        raise ValueError('Missing, duplicated or invalid OOF rows')


def fit_encoder(raw, indices, targets, preprocessing, configuration, seed, path,
                epochs=20, batch_size=512, threads=2, protocol_hash=''):
    """Targets contain ONLY fitting indices; raw cannot expose any partition's labels."""
    if set(raw) != {'numeric', 'categorical', 'counts', 'offsets'}:
        raise ValueError('Encoder raw input must contain covariates only')
    indices = np.asarray(indices, dtype=np.int64)
    targets = np.asarray(targets, dtype=np.float32)
    if targets.shape != indices.shape or len(np.unique(indices)) != len(indices):
        raise ValueError('Target/index mismatch')
    if not len(indices) or (indices < 0).any() or (indices >= len(raw['counts'])).any():
        raise ValueError('Invalid encoder fitting indices')
    if not np.isin(targets, [0, 1]).all():
        raise ValueError('Invalid encoder targets')
    fingerprint = dict(indices=array_hash(indices), targets=array_hash(targets),
                       protocol=protocol_hash, seed=seed, epochs=epochs, batch_size=batch_size)
    seed_everything(seed, threads=threads)
    model = make_model('B', configuration, preprocessing)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
    rng = np.random.default_rng(seed)
    start_epoch = 0
    path = Path(path)
    if path.exists():
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if saved['fingerprint'] != fingerprint:
            raise ValueError('Checkpoint fitting scope or protocol changed')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        rng.bit_generator.state = saved['numpy_rng']
        torch.set_rng_state(saved['torch_rng'])
        start_epoch = saved['epoch']
    loss_fn = torch.nn.BCEWithLogitsLoss()
    for epoch in range(start_epoch, epochs):
        model.train()
        positions = rng.permutation(len(indices))
        for start in range(0, len(positions), batch_size):
            chosen = positions[start:start+batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = batch_logits(model, 'B', raw, indices[chosen], 'cpu')
            loss = loss_fn(logits, torch.from_numpy(targets[chosen]))
            loss.backward(); optimizer.step()
        saved = dict(fingerprint=fingerprint, epoch=epoch+1, model=model.state_dict(),
                     optimizer=optimizer.state_dict(), numpy_rng=rng.bit_generator.state,
                     torch_rng=torch.get_rng_state())
        temporary = path.with_suffix('.tmp')
        torch.save(saved, temporary)
        temporary.replace(path)
    model.eval()
    return model
