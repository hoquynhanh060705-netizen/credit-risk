"""Optional CPU prefetch; atomically publish complete, unchanged full-TRAIN fits."""
from pathlib import Path
import numpy as np

from nb18_crossfit_hybrid import ROOT, STAGE, NB15, read, digest, atomic_json
from credit_risk.experiments.crossfit import fit_encoder
from credit_risk.experiments.hybrid import extract_embeddings


def main():
    protocol = read(STAGE/'protocol.json')
    fingerprint = digest(STAGE/'protocol.json')
    prep = read(NB15/'preprocessing.json')
    cache = STAGE/'cache'
    if not (cache/'complete.json').exists():
        raise ValueError('Main runner must complete input cache first')
    def arrays(split):
        return {name: np.load(cache/f'{split}_{name}.npy', mmap_mode='r')
                for name in ('numeric','categorical','counts','offsets')}
    raw = arrays('train')
    validation = arrays('validation')
    y_train = np.load(cache/'train_y.npy', mmap_mode='r')
    atomic_json(STAGE/'prefetch_source.json', dict(script_sha256=digest(Path(__file__)),
                protocol_sha256=fingerprint, target_scope='TRAIN only', planned_seeds=[43,44]))
    for seed in (43,44):
        destination = STAGE/f'seed_{seed}'
        if destination.exists():
            print(f'prefetch seed={seed} skipped: main directory exists', flush=True)
            continue
        work = STAGE/f'prefetch_seed_{seed}'
        work.mkdir(exist_ok=True)
        checkpoint = work/'full_train.pt'
        model = fit_encoder(raw, np.arange(len(y_train)), y_train, prep, protocol['encoder'], seed,
                            checkpoint, epochs=protocol['encoder_epochs'], protocol_hash=fingerprint)
        path = work/'validation_embeddings.npy'
        np.save(path, extract_embeddings(model, validation, np.arange(len(validation['counts']))))
        atomic_json(work/'validation_embeddings.json', dict(checkpoint_sha256=digest(checkpoint),
                                                           embeddings_sha256=digest(path)))
        # Never merge with a running seed. Rename fails if another process created
        # destination first; all source/target directories are verified in workspace.
        if ROOT not in work.resolve().parents or ROOT not in destination.resolve().parents:
            raise ValueError('Publication path escapes workspace')
        try:
            work.rename(destination)
            print(f'prefetch seed={seed} full_train_encoder status=complete',flush=True)
        except FileExistsError:
            print(f'prefetch seed={seed} not published: main already started',flush=True)


if __name__=='__main__':
    main()
