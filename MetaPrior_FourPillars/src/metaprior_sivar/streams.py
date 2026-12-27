"""Stable, domain-separated keys. No pooled RNG state or Python hash seeds."""
from __future__ import annotations

from dataclasses import dataclass, astuple
import hashlib
import json

import numpy as np


@dataclass(frozen=True)
class Stream:
    study_id: str
    track: str
    origin_id: str
    replay_id: int
    role: str

    def generator(self) -> np.random.Generator:
        fields = json.dumps(astuple(self), separators=(",", ":"), default=str).encode()
        words = np.frombuffer(hashlib.sha256(fields).digest(), dtype="<u4")
        return np.random.Generator(np.random.Philox(np.random.SeedSequence(words)))

    def keys(self, n: int) -> tuple[int, ...]:
        return tuple(self.generator().bit_generator.random_raw(n).tolist())


def rng(study_id, track, origin_id, replay_id, role):
    return Stream(study_id, track, origin_id, replay_id, role).generator()


def scenario_keys(study_id, track, origin_id, replay_id, role, n):
    return Stream(study_id, track, origin_id, replay_id, role).keys(n)
