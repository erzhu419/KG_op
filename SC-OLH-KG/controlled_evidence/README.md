# Certification and fallback diagnostics for Paper 1

The [three-page supplement](supplement.pdf) reports what changed when we removed individual prior components or shared the query fallback. It accompanies the [certification manuscript at 42d030f0](https://github.com/erzhu419/KG_op/tree/42d030f0dbb9f4bbc778f96cb63cd8df0460c328/OR_Submission_GP_FTA_Candidate_20261212). The main release remains unchanged. This additional study reuses previously studied tasks and ends at verification.

**Eight historical keys prevented the independent audit of the whole panel.** The 784 new streams produced 727 certifications and 57 abstentions. Those counts describe the prescribed test. They cannot establish operating safety or the cost of deployed policies. No stream was deleted, no prior draws were repurchased and no replacement test was conducted.

## Reproduce the tables from aggregate evidence

Run these commands from this directory with Python 3.10 or later. The standard library suffices for the first three checks. A PDF build also uses pdfLaTeX with the packages in the TeX preamble.

~~~bash
sha256sum --check SHA256SUMS
python3 -I -B aggregate_check.py
python3 -I -B render.py | cmp - tables.tex
out=$(mktemp -d)
pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error -output-directory="$out" supplement.tex
~~~

[summary.json](summary.json) retains verification counts by arm, domain and group, observed stopping prefixes, fees, model origins and stage digests. [paired.json](paired.json) contains the eight certification cross-tabs. For each ordered pair, task_net counts tasks with a difference of −2, −1, 0, +1 or +2 in the number of certified streams, left minus right. These tables use the planned arm labels for description only. They are separate from the two unresolved families of four cost contrasts.

[provenance.json](provenance.json) records the reasons for withholding audit outcomes. It reports key-level categories, with no policy vectors or raw outcomes. The ordinal conflict_group links requests for the same affected stream only within this inventory. A key includes the task, exact policy, sampling distribution, draw count and audit seed. Two roles or repeated streams may request the same key. Of the 40 distinct non-anchor historical matches, 32 met the identity conditions. None were used for new outcome comparisons. Among the eight unresolved keys, three involved traffic, three involved facilities, and two involved the same grid stream. A check of 86 metadata files from the four affected campaigns found no occurrence of the 15 full raw-file SHA-256 digests. This search cannot exclude an independently retained external record.

## What the evidence covers

- [The execution code](https://github.com/erzhu419/KG_op/tree/47ea908a9ff7514d14d6b0f71696d6c2d4b1c441/SC-OLH-KG/controlled_extensions) fixes the roster, budgets and audit rules. The original preflight stopped because the historical program had appended three seal fields. The reviewed correction checks the two exact file identities and reconstructs the original bytes. A single same-directory recovery then verified the historical index without new simulations.
- During fitting, a launch acknowledgement timed out. The original process had completed all four items in its shard. A second launch failed the exclusive directory check before work. Both exits were retained. Unique item receipts, the expense journal and the independent stage verification confirmed all 16 model identities and zero new source draws. Seven models were fitted from archived inputs and nine reused.
- The four completed stages are source fitting, search, nomination and verification. Validation of the requested audit identities found eight uncorroborated matches. The controller refused the entire outcome stage before opening a new audit claim. The remaining online allowance cannot resolve a missing historical link.
- The frozen design requires a supporting chain of digests, independent corroborating decisions and audits, or the applicable independently recorded primary-policy witness. A present-day digest alone cannot supply that evidence. A copied score cannot authenticate an additional audit. Reconsideration would require an independently checkable historical witness for every conflict and a separately reviewed recovery on the same sealed run.
- The planned endpoint is mean deployed cost, with anchor cost for abstentions, over two streams per task. The four structural arms are paired with the full cold-start prior. Facility contrasts are S0 minus S1 and S1 minus C under each initialization. No endpoint means, confidence intervals, Holm tests or independent operating-risk estimates are available for these comparisons.

## Reproduction boundary

The public checks reconcile the released aggregates and regenerate all six tables. They do not reconstruct private stream identities, authenticate the original job exits, or rerun search, fitting or simulation. [server/pretruth_report.py](server/pretruth_report.py) and [server/paired_margins.py](server/paired_margins.py) preserve the exact source for the verification-only projection and paired counts. They require the retained scheduler environment, [release manifest](server/release.sha256), source files and original stage artifacts. The projection reads whitelisted historical fields and checks the saved fallback traces across all three online stages. The identities of full payloads rely on the completed stage checks. The author-side projection and schedules remain separate from the aggregate release.

An em dash in the facility table denotes missing historical counts of changes to the exact policy. Query indices, exact policies and rounded model keys were checked separately for S1. Their counts happen to agree here. The S1 comparison is made before and after fallback at the same state. It does not count downstream differences between two separate search trajectories.
