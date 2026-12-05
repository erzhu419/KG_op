The pushed branch resolves to `305ea9879725c40b67f8ef0721f9eb7de218e6d8`. All 14 tracked Candidate 1 files and `workflow/ROADMAP.md` match it byte for byte. [Verified GitHub commit](https://github.com/erzhu419/KG_op/commit/305ea9879725c40b67f8ef0721f9eb7de218e6d8)

**No P0 blockers. Two P1 items remain.**

- **Acquisition wording.** The shared margin reference, zero margins for uncertified controls, shared batch schedule, and arm-specific trust-region updates are now documented. But `workflow/ROADMAP.md:39–40` still says the comparisons “isolate pure” replication-policy effects, despite the different trust-region and alpha-spending rules disclosed in the brief at lines 162–163.
- **Per-arm alpha binding.** `_verify_arm_receipt` rejects malformed or mismatched labels when present, but accepts receipts with either or both labels deleted (`run_c1_qual_probe.py:410–412`). A read-only five-arm replay reproduced this. Manifest alphas still control replay, so scores were unchanged.

Cert B precedence, the floored and capped GP variance with the 256-point window, and the contract-capped payoff label `final_f_true_unpenalized_mean` all check out. Eight targeted tests passed under `-W error`. No files were written and no cluster hosts were contacted.

TIER1_VERDICT: NEEDS_FIX