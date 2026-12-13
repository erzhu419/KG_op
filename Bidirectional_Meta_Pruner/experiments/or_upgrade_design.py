"""Shared formal and micro schedules and budget rules without solver imports."""

import math

GRAPHS = ("canad_r02.1", "sndlib_abilene", "sndlib_polska", "canad_r05.5",
          "canad_r07.5", "sndlib_pdh", "sndlib_geant", "sndlib_france",
          "canad_r08.9", "siouxfalls_hop_scaled")
SCIP_GRAPHS = ("canad_r05.5", "sndlib_geant", "sndlib_france", "canad_r08.9")
STAGES = ("stage1-train", "stage1-fit", "stage2-cal", "stage2-seal",
          "stage3-target-highs", "stage4-target-scip", "aggregate")
BUDGET_SEC = 28 * 3600
SHUTDOWN_MARGIN_SEC = 10
LAUNCH_BOOKKEEPING_SLACK_SEC = 5
SUPERVISOR_SLACK_SEC = SHUTDOWN_MARGIN_SEC + LAUNCH_BOOKKEEPING_SLACK_SEC
MIN_CAP_SEC = SUPERVISOR_SLACK_SEC + 1
WORKER_CAP_LADDER = (96, 64, 48, 32, 24, 16, 12, 8, 4, 2, 1)

RECOVERY_STAGE = "stage1-fit-sioux"
V2_IMPORTED_FIT_GRAPHS = GRAPHS[:9]
V2_RECOVERY_GRAPH = GRAPHS[9]
SIOUX_RECOVERY_CAP_SEC = 18000
STAGE_SLOT_CAPS = {"stage2-cal": 16, "stage2-seal": 4}
TARGET_MAX_POOL_WORKERS = 16

V2_PARENT_COMMIT = "91259e731de93c6bc8f8adc03cb569ab01947940"
V2_RELEASE_SHA256 = "a238957f403400b3a44884a1a0a2028541110ae512308b81331054feb198fea2"
V2_CODE_HASH = "ec40022f973d13a5a4e9a29b43fbd8ecbe9e6f71466e91386ba3c4a9cdb8f86b"
V2_TRAIN_SEAL_RAW_SHA256 = "07abb35a784875d5297074dacc620a244e0990b53a61b4c6c00126e7b6f45fd2"
V2_TRAIN_SEAL_INTERNAL_SHA256 = "ed700156511215fb6782dbc9631bbf78f2ff2c9e1db3c05063b8e41ed7df2ec9"
V2_EXPECTED_TRAIN_SPENT_SEC = 15618
V2_EXPECTED_CARRIED_SPENT_SEC = 38739
V2_EXPECTED_RESERVED_SEC = 100798
V2_EXPECTED_RELEASED_RESERVATION_SEC = 62059
V2_FORENSIC_WITNESS_SHA256 = "997c7f2c0946910d8f86ed963ed184bbaae682c374744b5d954e0e5b2ba6ba9b"

# Extracted from the post-halt witness above. No stage seal exists for these fits.
# Ledger pin covers dispatch.encode({stage/filename: raw_sha256}) for both stages.
V2_LEDGER_WITNESS_SHA256 = "e085c45491b1be13a854997583a0edf3a3c747368985166f633dd829f17ba3cc"
V2_SIOUX_CLAIM_SHA256 = "99f3ddd820179c2463c331dc2146b9ded6204752dfdead4a1e71ab3e03d066b6"
# SHA256 of dispatch.encode(scheduler_shows[tid]["record"]) from
# 04_remote_v2_forensic_snapshot.json, before any projection or accounting.
V2_SCHEDULER_RECORD_SHA256 = {
    "t231565": "a961f45b25c15c180046efda9fe8b2c0852cf7b7aede0176be2718562f1708e7",
    "t231566": "a77e01f109d14fe7844b27871c6636b261eeca1a6bd632a80f0f210dd1988f04",
    "t231567": "fb12c2f126b0c6e360a9c76d5ca24cbda932ad0a20bf204141b085b71bfdc142",
    "t231568": "a05204049f3195bd301a76ef711c25715b7b0fb05dd168e9918a0b677f5ad752",
    "t231569": "a3e2bd78d5079b67b16b4084865825bc12d775f45ad827bb477c0b454525c788",
    "t231570": "e761e2a5b6c15562b5a72f5775f967eab561b0365ff41c19adedb04aee442e1f",
    "t231571": "23fe676fdf7a2e0ed7f8cd34948fe76aa41fb0d328d0f0fe089a7e6424576af8",
    "t231572": "a0f7f5829a61977fb8e72cb39e04d3e474da5b31177dfdd05174dbee74e7c659",
}
# The stage is from the signature, and the shard bounds are cpu_parallel_start/end.
V2_SCHEDULER_WITNESS = {
    "t231565": dict(
        stage="stage1-train", start=0, end=150, node="node005", cpu_cores=38,
        status="done", exit_code=0, alive_pids=[594948], started_at=1797153606.7608364,
        backend_finished_at=1797153693.6381156, finished_at=1797153693.6381156,
        signature="KG_op/BMP/or_upgrade_v2/stage1-train/0-150"),
    "t231566": dict(
        stage="stage1-train", start=150, end=300, node="node003", cpu_cores=38,
        status="done", exit_code=0, alive_pids=[50224], started_at=1797153606.6914618,
        backend_finished_at=1797153695.966248, finished_at=1797153695.966248,
        signature="KG_op/BMP/or_upgrade_v2/stage1-train/150-300"),
    "t231567": dict(
        stage="stage1-train", start=300, end=450, node="node002", cpu_cores=38,
        status="done", exit_code=0, alive_pids=[167791], started_at=1797153606.8063607,
        backend_finished_at=1797153691.6757655, finished_at=1797153691.6757655,
        signature="KG_op/BMP/or_upgrade_v2/stage1-train/300-450"),
    "t231568": dict(
        stage="stage1-train", start=450, end=600, node="node001", cpu_cores=38,
        status="done", exit_code=0, alive_pids=[634315], started_at=1797153606.664303,
        backend_finished_at=1797153694.8262756, finished_at=1797153694.8262756,
        signature="KG_op/BMP/or_upgrade_v2/stage1-train/450-600"),
    "t231569": dict(
        stage="stage1-fit", start=0, end=3, node="node005", cpu_cores=3,
        status="done", exit_code=0, alive_pids=[595737], started_at=1797153784.9241467,
        backend_finished_at=1797154167.0375164, finished_at=1797154167.0375164,
        signature="KG_op/BMP/or_upgrade_v2/stage1-fit/0-3"),
    "t231570": dict(
        stage="stage1-fit", start=3, end=6, node="node003", cpu_cores=3,
        status="done", exit_code=0, alive_pids=[51073], started_at=1797153784.7411077,
        backend_finished_at=1797154859.8489892, finished_at=1797154859.8489892,
        signature="KG_op/BMP/or_upgrade_v2/stage1-fit/3-6"),
    "t231571": dict(
        stage="stage1-fit", start=6, end=8, node="node002", cpu_cores=2,
        status="done", exit_code=0, alive_pids=[168554], started_at=1797153784.8125775,
        backend_finished_at=1797154578.3493767, finished_at=1797154578.3493767,
        signature="KG_op/BMP/or_upgrade_v2/stage1-fit/6-8"),
    "t231572": dict(
        stage="stage1-fit", start=8, end=10, node="node001", cpu_cores=2,
        status="failed", exit_code=137, alive_pids=[635392], started_at=1797153784.724643,
        backend_finished_at=1797162287.71992, finished_at=1797162287.71992,
        signature="KG_op/BMP/or_upgrade_v2/stage1-fit/8-10"),
}
V2_FIT_WITNESS = {
    "canad_r02.1": {
        "json_sha256": "4c7e584c360b42c9d1d231b71b46bb05e4d8515d4a9b23112853f73cac0328a7",
        "pkl_sha256": "4aa681c9ac9ed422b041cbb78bfb6501cad5ab6374725619eed5408428ff8ce5",
        "folds_sha256": "1eec4ac519e7152ec3f19c476bd0e5f09e7926cbe2b8ea8242c432ae53e38f4c",
        "claim_sha256": "4e274b581d9549ae70dc63a337b4ce11350debfce7a6b63acd1678e5217422f7",
        "before_cal_sha256": "956f9139523ebf4d07bdcdd2d7dcf9809be0585401079345daa6b224225a0ada",
    },
    "canad_r05.5": {
        "json_sha256": "e9ed740ce0b7a0e0bdaa4d35fb7fccfc3b674b9e5c919d75f1322692dbf0c529",
        "pkl_sha256": "def0e3df5be35bd754c6c3aea2c71972ea98642b50c812f6d69236cc65442a64",
        "folds_sha256": "1439e359e178c1ff526231d59103fe0ab927b9b795b9e294c0a60f2f6c84e842",
        "claim_sha256": "ae6d1491ba457b84076d69e0cd61fcc5f05b0bb024abcd9be95b01be1b7bbc51",
        "before_cal_sha256": "c9f361fb06e620c624fcd39dab85d171421b79c0f2b4fa0c4ff4814ec290ffd9",
    },
    "canad_r07.5": {
        "json_sha256": "6ce9389e42d48c6aa1c0ef36ee290da10393bf94cae40c852f6f5e665cca18a8",
        "pkl_sha256": "36a8cebfd4e76c0d3c90ebae364422ca5b4a6404f9b39ab5870b72439b8d6fa1",
        "folds_sha256": "3af17c3385d3d9efc4675309113a5aebcc3608ff8cedc02ab91c4f94c26c9888",
        "claim_sha256": "f5a7e6880b0091086f7c9d4cd6e9eb2d4a3941a9dcae0f59802f677bb4116089",
        "before_cal_sha256": "5ce6e9ef656ff998accc1879a1fe90a6585054ae2c149857622fa3d7d6bea516",
    },
    "canad_r08.9": {
        "json_sha256": "f7802517c11751a074d82106924c1cb483517378a768edb28e2995272e9e46ad",
        "pkl_sha256": "59958af0297000d4d45c6579c0d0f518e8b25fffda651cf26cdf4d47ec5c12fd",
        "folds_sha256": "f35141a01b336fbfc697a925098676948c9c4344d681fe1dac294ad8b99e3199",
        "claim_sha256": "45b1d074f0a2292e20452a7dc75ef103a1aa186ec29162bd90b8736eb4f50bd1",
        "before_cal_sha256": "9eecdcf40471b932dfb21956b760ebf21230175b958dddaf8e23665a3c5f108a",
    },
    "sndlib_abilene": {
        "json_sha256": "8797c19ec6b649ccf4d9e909c743ad5011fdedc9139d7c0efe0a36ad3eb1d0c1",
        "pkl_sha256": "cef9a8ef986f0b4fa598330077b6fee16d1d11d5dcef62b3cd6d056460ed99dd",
        "folds_sha256": "d6b500ef10e098dde23b4bd41e0ed5c7d8e1de0ac3a988f01ad6f6fe4f337bfd",
        "claim_sha256": "35474659d125408e70f117753481315df4fa573881204f429c42c07d6012ddb3",
        "before_cal_sha256": "b2f7f9dfd8bd7d8b07632463e9d31a3a14af18829658a62fc03b982848133911",
    },
    "sndlib_france": {
        "json_sha256": "6f6738155f65ca91c9313c119e4c458ef8feee9e62d35199884c22568bc5f319",
        "pkl_sha256": "9a67c18e2878d1e1845e6fd9c661991070b010a63da77aa97c096cfedfdc7e85",
        "folds_sha256": "07953288d17f146d1f3f55eee75ccdc68121e68e48bb828c69194633748fcc47",
        "claim_sha256": "b37cc4648d881b699a0448a8fbfcf8efc25d8f98bfe5b723f2d2cba839f0d1b2",
        "before_cal_sha256": "57d408fde38a992294d6a77a45afaa6ed5b3a826dbe3ab4f13f87f848dbfefc8",
    },
    "sndlib_geant": {
        "json_sha256": "235e17e0661b4cb200492a23f030a59fcfe2ae1a37fb35cf270a78dd14e81f24",
        "pkl_sha256": "0fbd3e960200a0bf738229ca8b8f39bd8451b42f7eae4ed5e358dae9f57a4d96",
        "folds_sha256": "4c12196237061b036010e249fcd3af2a46682eb18511bd07246391f4d9c47aeb",
        "claim_sha256": "9938b5e38c025f26d99f173727047b6a9f2e621a43d63e9daad72001e992779f",
        "before_cal_sha256": "7feed8eec2ab059cc6721f13015bfd1cf85d2440818bb40c541fa0c860be7212",
    },
    "sndlib_pdh": {
        "json_sha256": "283a99754b0ebcd8efa001b77fe81251fbe89b452b247e4369fa3109e8c545dd",
        "pkl_sha256": "7a015e2b1ccfdb298ea0da275de2604c74141a79c04dddf266e78ee3f73583c5",
        "folds_sha256": "b0796e5a5b60e5e32effbee07a5f164be224e8ec3c3127d576df1cf5cfc67935",
        "claim_sha256": "49d4b0fc28429e6e362a14d889354a2385b34d0b8d867e9c5f4a3d0cfb8f2a7a",
        "before_cal_sha256": "cf174fc7d3fb6a1e9be273a0bba62f47d47d81585f240d4e9b228fbcc6ab8182",
    },
    "sndlib_polska": {
        "json_sha256": "c3f77bae9012199881d9046b357435dd2e43079f4ed3da78f92919aa7cf02a15",
        "pkl_sha256": "6928bf5b339478a16626a955b8670892e218975aa0f41f4ab2c7eaeaf2542d07",
        "folds_sha256": "e286371cc1f9dd3897e2cbb291cbe1fea2f94d6394ac82dd8a5aa01fd7d11bca",
        "claim_sha256": "32981946ee08e014afa386402cc869a643453e0745ea4f7db0e3a7b2f5589c6f",
        "before_cal_sha256": "b71023c48f3e142ec83a0aa72887c468011a6d89e3c7ccd3e607a4fbfde01735",
    },
}


def stage_counts(n_target=48):
    if n_target not in (32, 48):
        raise ValueError("target gate closed")
    return dict(zip(STAGES, (600, 10, 750, 10, 10 * n_target, 4 * n_target, 1)))


def dispatch_stage_count(stage, n_target=48):
    return 1 if stage == RECOVERY_STAGE else stage_counts(n_target)[stage]


def target_workers(n_target, width):
    if type(width) is not int or width not in WORKER_CAP_LADDER:
        raise ValueError("invalid worker cap")
    counts = stage_counts(n_target)
    return {s: min(width, counts[s]) for s in STAGES[4:]}


def downstream_reserve_sec(stage, n_target, max_workers):
    """Hold the full per-worker floor even for later pools that might shrink."""
    if stage not in STAGES[4:]:
        return 0
    if (not isinstance(max_workers, dict)
            or any(type(w) is not int for w in max_workers.values())
            or max_workers != target_workers(n_target, max_workers.get(STAGES[4]))):
        raise ValueError("invalid sealed target worker caps")
    return MIN_CAP_SEC * sum(
        max_workers[s] for s in STAGES[STAGES.index(stage) + 1:])


def worker_cap_sec(spent_sec, total, size, workers, *, reserve_sec=0, pool_workers=None):
    """Fixed whole seconds. Even an uneven gated shard gets the same time per core."""
    if not (0 <= spent_sec < BUDGET_SEC and 1 <= workers <= size <= total and reserve_sec >= 0):
        raise ValueError("budget or shard outside protocol")
    remaining = BUDGET_SEC - math.ceil(spent_sec) - reserve_sec
    if pool_workers is None:
        cap = remaining * size // (total * workers)
    elif workers <= pool_workers <= total:
        cap = remaining // pool_workers
    else:
        raise ValueError("invalid worker pool")
    if cap < MIN_CAP_SEC:
        raise ValueError("insufficient worker-seconds for safe admission")
    return cap


def stage_items(stage, n_target=48, *, micro=False):
    if stage == RECOVERY_STAGE:
        if micro:
            raise ValueError("Sioux recovery is formal only")
        return [(V2_RECOVERY_GRAPH, 0)]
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
