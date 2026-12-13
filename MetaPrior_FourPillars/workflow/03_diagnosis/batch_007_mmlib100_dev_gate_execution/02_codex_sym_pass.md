- HEAD `555476cc` symmetrizes only the mathematically symmetric `n × n` training prior across all solver paths. `K[n:]` remains byte-for-byte unchanged.
- Frozen `source_digest()` matches `320e4ad9af14f196bb5faf1a52b6b105027640ffec0a4c3375abbdee3b80c972`.
- All 290 tests passed.
- Nonblocking caveat: the new regression also passes on the parent here. An independent seed reproduced the original failure and confirmed the fix.

VERDICT: PASS (P0=0)