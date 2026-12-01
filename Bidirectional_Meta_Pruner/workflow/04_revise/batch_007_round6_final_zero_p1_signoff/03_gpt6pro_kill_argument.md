YAML

`p0_count: 0
p1_count: 1
submission_ready: false
or_desk_reject_risk: low
new_experiments_required: false`

| Round-5 blocker | Status | Verification at e6149cb |
| --- | --- | --- |
| **1 · Theorem 4(b) executable scope, p. 13** | **CLOSED** | The remark correctly assigns $\epsilon+10^{-12}$ to calibration and live callbacks and $\epsilon+10^{-9}$ to the combined in-budget procedure. A terminal deterministic receipt uses a valid full-domain lower bound, so its true gap is at most the latter threshold, subject to the stated rounding qualification. Any combined false stop above that threshold must therefore be a callback false stop, whose probability is bounded by $\alpha$ under the theorem’s premises. |
| **2 · Fail-closed reviewer package** | **OPEN** | The clean command produced **8 CSVs and 6 figures**. Read-only verification passed. Under ordinary Python, the altered discovery vector, duplicated manifest, missing diagnostic, and corrupted receipt total each exited nonzero. Other inputs that contradict the advertised checks still produce PASS, including one that silently removes an arm from an emitted table. |
| **3 · Tables EC.9–EC.11, pp. 41–42** | **CLOSED** | Across Tables 1–3 and EC.8–EC.11, **844 displayed numeric entries matched** at the reported precision. This includes all **40** archive-specific ID means across 20 family–arm rows, all 13 previously incorrect cells, and the EC.11 values **4,771.6**, **5,688.9**, **3,797.8**, and **25.4 / 55.3**. Both undefined crossover entries also agree. |

**Submission decision: hold for one reviewer-package correction.** I matched all four attachments and the 12 constituent manuscript files to the pinned commit. The clean run reproduced all four Holm rejections, the protected arm’s **191 GOOD / 0 BAD / 0 AMBIGUOUS / 97 uncertified**, **44.92602643** paid hours from 229 receipts, and the Study 1 contrast at **$p=0.4419$**. The 30 counted main pages and 11 EC pages meet the regular-manuscript length limits. main_round6.pdf 01_manuscript_r6_bundle.txt [Operations Research](https://pubsonline.informs.org/page/opre/submission-guidelines?utm_source=chatgpt.com)

**The remaining P1 is the verifier’s success claim.** These failures were reproduced on disposable copies of the pinned package. reproduce_all_tables_and_figures(1).py README(5).md

| Location | What still exits 0 | Minimal correction |
| --- | --- | --- |
| EC.9–EC.10 arm loop, lines 439–448 | Replacing CS-Cold with a second Cold-Start in the MMCN arm list produced an EC.9 CSV with **two Cold-Start rows and no CS-Cold**. The command still reported all archive means verified. | Before iterating, require ten entries and exact set equality with the ten expected arm names for that family. |
| Study 1 audit, README §1 item 7 and lines 845–855, 881–884 | Changing EC.5 Primary ID Nearest-Context’s 1% count from **287 to 0** passed. The script checks the four-cell Agg-Loc total. It also accepts changes to EC.4’s Archive 0 $q_Y$ and EC.7’s G1 mean LP gap. | Check all eight printed EC.5 count pairs, or narrow the “all gap counts” claim. Describe the EC.4 and EC.7 checks as aggregate checks unless the individual displayed values are also compared. |
| Table 2 paired components, lines 236–258 | Changing the sealed H_III_1/vs_Cold degrees of freedom from **47 to 1** passed. The calculation correctly uses 47. Only the two Welch rows compare degrees of freedom with the sealed reference. | Add c["df"] == ref["df"] == 47 to the eleven paired-row checks. |
| Entry point, lines 910–915 | With PYTHONOPTIMIZE=1, the documented command accepted **2,131 copies of one manifest line** and announced that its pinned digest passed. Python had disabled the assert statements. | Reject optimized execution at startup with if not __debug__: raise RuntimeError(...), or use explicit exceptions for validation. |

The strongest reason to withhold sign-off is the missing-arm case: the reviewer can receive an incomplete table alongside an unconditional success message. The remaining work is confined to the verifier and its documentation. Both studies can stay sealed.
