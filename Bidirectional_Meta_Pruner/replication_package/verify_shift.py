"""Study 1 secondary spatial-shift audit from sealed paired summaries."""
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path

from scipy.stats import t

DATA = Path(__file__).resolve().parent / "data"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sealed(name, digest):
    raw = (DATA / f"phase1b_tracka_{name}.json").read_bytes()
    require(sha256(raw).hexdigest() == digest, f"Changed Study 1 summary: {name}")
    return json.loads(raw)


def verify():
    results = sealed("confirmation_summary", "b41df149b358ff10dbe9f4393105043ffa1f5fd891c6b4e00432b447db7e5af4")
    diag = sealed("v2_diagnostics", "cf0d67910420ccb443446e81ca41f598865a7477a5e76d384bd40d33a909588b")
    dynamic, cold = "Dynamic-RstarQ", "Online-Cold"
    rows = diag["extra_welch_satterthwaite_contrasts"]["Spatial_OOD_T_K_2pct"]
    pair, = [r for r in rows if (r["arm_a"], r["arm_b"]) == (dynamic, cold)]
    details = {}
    proofs = {dynamic: 0, cold: 0}
    for regime in ("F_primary", "F_mixed"):
        stats = pair["per_regime"][regime]
        key = regime + "__Spatial_OOD"
        arms = results["per_slice_arm_summary"][key]["arms"]
        n = stats["n"]
        require(n == 72 and arms[dynamic]["b0_pathwise_protected_rate"] == 1, "Target count or B0")
        for arm, field in ((dynamic, "mean_arm_a"), (cold, "mean_arm_b")):
            a = arms[arm]
            require(a["n_runs"] == 4*n and a["hit_K_2pct_rate"] == a["original_model_feasible_rate"] == 1
                    and a["T_stat_2pct_capped_mean"] == "not_applicable", "OOD hit or feasibility audit")
            require(abs(a["T_K_2pct_capped_mean"] - stats[field]) < 1e-6, "Discovery mean mismatch")
            proofs[arm] += round(4*n*a["delivered_global_2pct_rate"])
        # All hits imply zero targets with a Cold-only success on any archive.
        # The indicator of any such loss dominates the per-target mean hit drop.
        diff = stats["mean_diff_b_minus_a"]
        se = stats["sd_diff"] / sqrt(n)
        width = float(t.ppf(.975, n-1)) * se
        details[regime] = dict(n=n, saving_s=diff, ci95_s=[diff-width, diff+width],
                               variance=se**2, any_loss_targets=0,
                               loss_upper95_pp=100*(1-.05**(1/n)))
    saving = sum(x["saving_s"] for x in details.values()) / 2
    v = [x["variance"]/4 for x in details.values()]
    se = sqrt(sum(v))
    df = sum(v)**2 / sum(x*x/71 for x in v)
    width = float(t.ppf(.975, df)) * se
    require(abs(saving-pair["pooled_delta_b_minus_a"]) < 1e-6 and abs(se-pair["se"]) < 1e-6
            and abs(df-pair["df"]) < .0001 and proofs == {dynamic: 104, cold: 576}, "Pooled audit")
    saving = pair["pooled_delta_b_minus_a"]  # Pooled before rounding the regime means.
    # Positive lower limit is sufficient for the 10% overhead bound since times are nonnegative.
    require(saving > width and all(x["loss_upper95_pp"] < 5 for x in details.values()),
            "Secondary discovery margins")
    return dict(status="secondary_margins_met_post_hoc_intervals", regimes=details,
                dynamic_s=pair["pooled_mean_a"], cold_s=pair["pooled_mean_b"],
                saving_s=saving, se_s=se, df=df, ci95_s=[saving-width, saving+width],
                hits_and_feasible_per_arm=576, protected_dynamic=576, global_proofs=proofs)


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
