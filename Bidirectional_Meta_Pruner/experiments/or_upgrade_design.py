"""Shared formal and micro item schedules without native solver imports."""

GRAPHS = ("canad_r02.1", "sndlib_abilene", "sndlib_polska", "canad_r05.5",
          "canad_r07.5", "sndlib_pdh", "sndlib_geant", "sndlib_france",
          "canad_r08.9", "siouxfalls_hop_scaled")
SCIP_GRAPHS = ("canad_r05.5", "sndlib_geant", "sndlib_france", "canad_r08.9")
STAGES = ("stage1-train", "stage1-fit", "stage2-cal", "stage2-seal",
          "stage3-target-highs", "stage4-target-scip", "aggregate")


def stage_items(stage, n_target=48, *, micro=False):
    gs = GRAPHS[:1] if micro else GRAPHS
    if stage == "aggregate":
        return [("all", 0)]
    if stage not in STAGES:
        raise ValueError("unknown stage")
    if stage == "stage4-target-scip" and not micro:
        gs = SCIP_GRAPHS
    counts = {}
    for g in gs:
        if stage == "stage1-train":
            counts[g] = 12 if micro else 60
        elif stage == "stage2-cal":
            counts[g] = 6 if micro else (99 if g in SCIP_GRAPHS else 59)
        elif stage.startswith(("stage3", "stage4")):
            counts[g] = n_target
        else:
            counts[g] = 1
    # Round robin by graph, including the hard pair in every complete round.
    return [(g, i) for i in range(max(counts.values())) for g in gs if i < counts[g]]
