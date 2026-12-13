"""Commit Tier-2 seeds without sampling, or generate the frozen fresh cohort."""
import argparse
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys

import numpy as np

if __package__ and '.' in __package__:
    from ..diagnostic.identity import encode
    from .canonical_v2 import inputs_v2, support_count
else:
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from diagnostic.identity import encode
    from ckp_confirm.canonical_v2 import inputs_v2, support_count


GENERATOR_VERSION = 'ckp-confirm-fresh-v1'
RNG_ALGO = 'numpy.random.PCG64'
SIZES = (80, 100)
DENSITIES = (25, 50, 75, 100)
LOCAL_IDS = (101, 102, 103, 104)
KEYS = tuple(f'{d}_{n}_{idx}' for n in SIZES for d in DENSITIES for idx in LOCAL_IDS)
_PREFIX = 'KG_op:Paper3:TrackB:Tier2FreshV1:'


def seed_commitment() -> dict:
    """The hash preimage is exactly the JSON printed by the commitment CLI."""
    seeds = {}
    for key in KEYS:
        h = sha256((_PREFIX + key).encode('ascii'))
        seeds[key] = dict(seed_int=str(int.from_bytes(h.digest()[:16], 'big')),
                          seed_sha256=h.hexdigest())
    return dict(
        generator_version=GENERATOR_VERSION, rng_algo=RNG_ALGO,
        sizes=list(SIZES), densities=list(DENSITIES), local_ids=list(LOCAL_IDS),
        keys=list(KEYS), seeds=seeds, seed_prefix=_PREFIX,
        seed_derivation='seed_sha256 = SHA256(ASCII(seed_prefix + key)), '
                        'seed_int = unsigned big-endian first 16 digest bytes in decimal',
        rounding_rule='round comb(n, degree) * density / 100 to nearest integer, '
                      'ties to even using integer arithmetic',
        distribution=dict(
            draw_order=['W', 'B', 'C', 'P support', 'P values', 'D support', 'D values'],
            W='n iid uniform integers in [10, 50]',
            B='uniform integer in [50, sum(W) - 50]',
            C='n iid uniform integers in [1, 100]',
            P='2 times iid uniform integers in [1, 100] on i < j support, zero elsewhere',
            D='6 times iid uniform integers in [1, 100] on i < j < k support, zero elsewhere',
            support='Uniform without replacement via Generator.choice on lexicographic '
                    'upper tuples, size by rounding_rule, values assigned in draw order'),
        serialization='numpy.savez_compressed(C, P, D, W, B) by name in this order, '
                      'all <i8, scalar B',
        commitment_encoding='UTF-8 compact JSON with sorted keys and a final LF')


@lru_cache(maxsize=len(SIZES))
def _upper_indices(n):
    """Flat offsets in lexicographic order, shared by every seed of a given size."""
    i, j = np.triu_indices(n, 1)
    pairs = i * n + j
    # Row-major nonzero visits each upper pair followed by its admissible k's.
    pair, k = np.nonzero(j[:, None] < np.arange(n))
    triples = pairs[pair] * n + k
    pairs.flags.writeable = triples.flags.writeable = False
    return pairs, triples


def generate_one(key, seed_int) -> tuple[bytes, dict]:
    """Draw once from an independent PCG64 stream and validate the serialized NPZ."""
    if key not in KEYS:
        raise ValueError('unknown Tier-2 key')
    if type(seed_int) is str and seed_int.isascii() and seed_int.isdecimal():
        seed_int = int(seed_int)
    if type(seed_int) is not int or not 0 <= seed_int < 2**128:
        raise ValueError('expected unsigned 128-bit seed')
    d, n, idx = map(int, key.split('_'))
    rng = np.random.Generator(np.random.PCG64(seed_int))
    W = rng.integers(10, 51, size=n, dtype='<i8')
    weight_sum = int(W.sum())
    B = np.asarray(int(rng.integers(50, weight_sum - 49)), dtype='<i8')
    C = rng.integers(1, 101, size=n, dtype='<i8')

    pairs, triples = _upper_indices(n)
    m2 = support_count(n, 2, d)
    P = np.zeros((n, n), dtype='<i8')
    picked = rng.choice(len(pairs), size=m2, replace=False)
    P.ravel()[pairs[picked]] = 2 * rng.integers(1, 101, size=m2, dtype='<i8')

    m3 = support_count(n, 3, d)
    D = np.zeros((n, n, n), dtype='<i8')
    picked = rng.choice(len(triples), size=m3, replace=False)
    D.ravel()[triples[picked]] = 6 * rng.integers(1, 101, size=m3, dtype='<i8')

    buffer = BytesIO()
    np.savez_compressed(buffer, C=C, P=P, D=D, W=W, B=B)
    blob = buffer.getvalue()
    digest = sha256(blob).hexdigest()
    inputs_v2(blob, digest, key, mode='tier1_exact' if n == 80 else 'tier2_rounded')
    metadata = dict(npz_sha256=digest, n=n, d=d, idx=idx, capacity=int(B),
                    weight_sum=weight_sum, capacity_ratio=int(B) / weight_sum,
                    k_max=int(np.count_nonzero(np.cumsum(np.sort(W)) <= B)),
                    pair_nnz=m2, triple_nnz=m3)
    return blob, metadata


def generate_cohort(output_root: Path) -> dict:
    """Publish the input manifest only after all exclusive case writes succeed."""
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / 'tier2_manifest_inputs.json'
    for path in [manifest_path, *(output_root / key for key in KEYS)]:
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)

    commitment = seed_commitment()
    cases, metadata = {}, {}
    for key, seed in commitment['seeds'].items():
        folder = output_root / key
        folder.mkdir()
        blob, row = generate_one(key, seed['seed_int'])
        with (folder / 'canonical.npz').open('xb') as stream:
            stream.write(blob)
        cases[key] = row['npz_sha256']
        metadata[key] = row
    manifest = dict(cases=cases, metadata=metadata, commitment=commitment,
                    commitment_sha256=sha256(encode(commitment)).hexdigest())
    with manifest_path.open('xb') as stream:
        stream.write(encode(manifest))
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('commitment')
    generate = commands.add_parser('generate')
    generate.add_argument('output_root', type=Path, metavar='OUTPUT_ROOT')
    args = parser.parse_args(argv)
    result = seed_commitment() if args.command == 'commitment' else generate_cohort(args.output_root)
    sys.stdout.write(encode(result).decode('utf-8'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
