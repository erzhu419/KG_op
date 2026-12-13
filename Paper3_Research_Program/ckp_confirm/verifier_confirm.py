"""Authenticate confirmation inputs and replay certificates with frozen Stage-2b rules."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

if __package__ and '.' in __package__:
    from ..ckp_stage2 import verifier as v1
    from ..ckp_stage2b import verifier_v2
else:
    if __name__ == '__main__' and not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ckp_stage2 import verifier as v1
    from ckp_stage2b import verifier_v2

if __package__:
    from . import canonical_v2
else:
    from ckp_confirm import canonical_v2


ProofVerificationError = verifier_v2.ProofVerificationError


def verify_proof_confirm(npz_source, expected_npz_sha, proof_or_path, *,
                         input_mode='tier1_exact', max_enum_total=2_000_000,
                         expected_proof_sha256=None) -> dict:
    """Only the fresh, non-80 input adapter may use rounded supports."""
    v1._check(input_mode in canonical_v2.MODES, 'invalid input mode')
    if input_mode == 'tier1_exact':
        return verifier_v2.verify_proof_v2(
            npz_source, expected_npz_sha, proof_or_path, max_enum_total=max_enum_total,
            expected_proof_sha256=expected_proof_sha256)

    try:
        if isinstance(npz_source, (bytes, bytearray, memoryview)):
            blob = bytes(npz_source)
        elif hasattr(npz_source, 'read'):
            blob = bytes(npz_source.read())
        else:
            blob = Path(npz_source).read_bytes()
        sha = sha256(blob).hexdigest()
        v1._check(sha == v1._sha(expected_npz_sha), 'wrong NPZ hash')
        if type(proof_or_path) is dict:
            v1._check(expected_proof_sha256 is None, 'proof hash requires a file')
            proof = proof_or_path
        else:
            path = Path(proof_or_path)
            raw = path.read_bytes()
            if expected_proof_sha256 is not None:
                v1._check(sha256(raw).hexdigest() == expected_proof_sha256, 'wrong proof hash')
            if path.suffix == '.gz':
                raw = gzip.decompress(raw)
            proof = json.loads(raw.decode('utf-8'), object_pairs_hook=v1._json_object,
                               parse_constant=v1._invalid_number)
        v1._check(type(proof) is dict and v1._sha(proof['npz_sha256']) == sha,
                  'proof npz_sha256 mismatch')
        d, n, idx = map(int, proof['case_key'].split('_'))
        if n == 80:
            # Delegate on the authenticated snapshots. Streams may be exhausted
            # and reopening a path could select different bytes after dispatch.
            return verifier_v2.verify_proof_v2(blob, sha, proof, max_enum_total=max_enum_total)
        data = canonical_v2.inputs_v2(blob, sha, proof['case_key'], mode='tier2_rounded')
        return verifier_v2.verify_proof_arrays_v2(*data, proof, max_enum_total=max_enum_total)
    except ProofVerificationError:
        raise
    except Exception as exc:
        raise ProofVerificationError(f'invalid input: {exc}') from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-mode', choices=canonical_v2.MODES, default='tier1_exact')
    parser.add_argument('npz_path', metavar='NPZ_PATH')
    parser.add_argument('expected_sha', metavar='EXPECTED_SHA')
    parser.add_argument('proof_json', metavar='PROOF_JSON')
    args = parser.parse_args(argv)
    try:
        result = verify_proof_confirm(args.npz_path, args.expected_sha, args.proof_json,
                                      input_mode=args.input_mode)
    except ProofVerificationError as exc:
        print(f'verification failed: {exc}', file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
