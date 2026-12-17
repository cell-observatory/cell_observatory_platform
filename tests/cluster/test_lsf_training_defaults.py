"""Janelia LSF training defaults: 24 h jobs, hourly wall-clock checkpoints on top of the per-epoch
ones, and a bounded resubmit-until-done chain. Checked on the cluster files and on representative
recipes as Hydra composes them. Smoke, performance and evaluation recipes keep their own short
limits and do not chain."""

import re
from pathlib import Path

import pytest
from hydra import compose, initialize
from omegaconf import DictConfig, OmegaConf

from cell_observatory_platform.training.helpers import parse_duration
from cell_observatory_platform.training.hooks import PeriodicCheckpointer
from cell_observatory_platform.training.loops import BaseTrainer

REPO = Path(__file__).resolve().parents[2]
JANELIA_CLUSTERS = sorted((REPO / "configs" / "clusters").glob("janelia_*.yaml"))

# the training defaults every Janelia queue shares
TIMELIMIT_MIN = 24 * 60
CHECKPOINT_INTERVAL_S = 3600
CHAIN_JOBS = 7
CHAIN_MIN_RUNTIME_S = 1200
CHAIN_MAX_STALLED_LINKS = 2
RUNLIMIT_WARNING_MIN = 15

SAM2 = "experiments/janelia/sam2_study"
BRINGUP = "experiments/janelia/tests/2026_09_01/sam2"
TORCH_RECIPES = [
    f"{SAM2}/recipe/recipe_r1",
    f"{SAM2}/recipe/recipe_r3",
    f"{SAM2}/stage1_lr/lr_base",
    f"{SAM2}/stage1p5_tile/tile_adapt",
    f"{SAM2}/stage2_ablations/abl_base",
    f"{BRINGUP}/base_sam2_torch",
]
DEEPSPEED_RECIPES = [f"{BRINGUP}/base_sam2_deepspeed"]


def _minutes(timelimit) -> int:
    """Minutes of a ``bsub -W [hours:]minutes`` value, as a string or as the integer YAML makes of it."""
    if isinstance(timelimit, int):
        return timelimit
    hours, _, minutes = str(timelimit).rpartition(":")
    return int(hours or 0) * 60 + int(minutes)


def _compose(name: str) -> DictConfig:
    with initialize(config_path="../../configs"):
        return compose(config_name=name)


def _hook_entries(cfg: DictConfig, name: str = "periodic_checkpointer") -> list:
    return [h for h in cfg.hooks.hooks_list if h.name == name]


def _checkpoint_hook(cfg: DictConfig, tmp_path) -> PeriodicCheckpointer:
    """The checkpoint hook a trainer builds for this recipe: the recipe's own hook entry, cluster
    settings and job type, on a trainer reduced to that one hook."""
    (entry,) = _hook_entries(cfg)
    trainer = BaseTrainer(
        OmegaConf.create(
            {
                "job_type": cfg.job_type,
                "clusters": {"checkpoint_time_interval": cfg.clusters.get("checkpoint_time_interval")},
                "loggers": {
                    "event_recorder": {"_target_": "cell_observatory_platform.training.loggers.EventRecorder"},
                    "event_writers_list": {"_target_": "cell_observatory_platform.training.loggers.EventWriterList"},
                    "event_writers": [
                        {
                            "name": "local",
                            "save_dir": str(tmp_path),
                            "step_scalars_prefix": "s",
                            "epoch_scalars_prefix": "e",
                        }
                    ],
                },
                "hooks": {"hooks_list": [OmegaConf.to_container(entry, resolve=False)]},
            }
        )
    )
    (hook,) = trainer._hooks
    assert isinstance(hook, PeriodicCheckpointer)
    return hook


def _wall_clock_interval(hook: PeriodicCheckpointer):
    return None if hook._clock is None else hook._clock.interval_s


# ------------------------------------------------------------ cluster files --
def test_the_janelia_cluster_files_are_found():
    assert [p.stem for p in JANELIA_CLUSTERS] == [
        "janelia_a100",
        "janelia_b300",
        "janelia_h100",
        "janelia_h200",
        "janelia_l4",
    ]


@pytest.mark.parametrize("path", JANELIA_CLUSTERS, ids=lambda p: p.stem)
def test_janelia_cluster_file_sets_the_training_defaults(path):
    cfg = OmegaConf.load(path)
    assert cfg.launcher_type == "lsf"
    assert _minutes(cfg.timelimit) == TIMELIMIT_MIN
    assert cfg.get("checkpoint_time_interval") is not None
    assert parse_duration(cfg.checkpoint_time_interval) == CHECKPOINT_INTERVAL_S
    assert cfg.chain_jobs == CHAIN_JOBS
    assert cfg.chain_min_runtime == CHAIN_MIN_RUNTIME_S
    assert cfg.get("chain_max_stalled_links") == CHAIN_MAX_STALLED_LINKS
    assert cfg.get("runlimit_warning_minutes") == RUNLIMIT_WARNING_MIN


def test_an_unquoted_time_limit_is_read_as_base_60_minutes():
    """Why the cluster files quote "24:00": YAML makes 2880 of 48:00, which bsub -W also reads as 48 h."""
    assert OmegaConf.create("timelimit: 48:00").timelimit == 2880
    assert OmegaConf.create('timelimit: "24:00"').timelimit == "24:00"
    assert _minutes(2880) == 48 * 60 and _minutes("24:00") == TIMELIMIT_MIN and _minutes("00:15") == 15


# ------------------------------------------------------- production recipes --
@pytest.mark.parametrize("name", TORCH_RECIPES + DEEPSPEED_RECIPES)
def test_production_recipe_composes_to_24h_jobs_in_a_bounded_chain(name):
    cfg = _compose(name)
    assert cfg.clusters.launcher_type == "lsf" and cfg.job_type == "train"
    assert _minutes(cfg.clusters.timelimit) == TIMELIMIT_MIN
    assert cfg.clusters.chain_jobs == CHAIN_JOBS
    assert cfg.clusters.chain_min_runtime == CHAIN_MIN_RUNTIME_S
    assert cfg.clusters.get("chain_max_stalled_links") == CHAIN_MAX_STALLED_LINKS
    assert cfg.clusters.get("runlimit_warning_minutes") == RUNLIMIT_WARNING_MIN


@pytest.mark.parametrize("name", TORCH_RECIPES + DEEPSPEED_RECIPES)
def test_production_recipe_checkpoints_hourly_and_each_epoch(name, tmp_path):
    cfg = _compose(name)
    assert _wall_clock_interval(_checkpoint_hook(cfg, tmp_path)) == CHECKPOINT_INTERVAL_S
    if name in TORCH_RECIPES:
        assert cfg.backend == "TORCHTITAN"
        assert cfg.trainer_loop.checkpoint_every_n_epochs == 1
        assert cfg.checkpoint.checkpoint_manager.keep_latest_k == 3
    else:
        assert cfg.backend == "DEEPSPEED"
        assert cfg.checkpoint.checkpoint_manager.save_period == 1


# ------------------------------------------- recipes that keep their own values --
def test_chain_smoke_keeps_its_short_limit_chain_and_interval(tmp_path):
    cfg = _compose(f"{SAM2}/stage1_lr/chain_smoke")
    assert _minutes(cfg.clusters.timelimit) == 20
    assert (cfg.clusters.chain_jobs, cfg.clusters.chain_min_runtime) == (3, 300)
    assert _wall_clock_interval(_checkpoint_hook(cfg, tmp_path)) == 300


@pytest.mark.parametrize(
    "name", [f"{SAM2}/stage1_lr/chain_smoke_mini", f"{SAM2}/stage2_ablations/mini_channel", f"{SAM2}/stage1p5_tile/tile_adapt_mini"]
)
def test_mini_recipes_stay_single_15_minute_jobs(name):
    cfg = _compose(name)
    assert _minutes(cfg.clusters.timelimit) == 15
    assert cfg.clusters.chain_jobs == 1


@pytest.mark.parametrize("name", [f"{SAM2}/recipe/bench_base", f"{SAM2}/recipe/bench_base_ds"])
def test_performance_probes_stay_single_4_hour_jobs_without_checkpoints(name):
    cfg = _compose(name)
    assert cfg.clusters.launcher_type == "lsf"
    assert _minutes(cfg.clusters.timelimit) == 4 * 60
    assert cfg.clusters.chain_jobs == 1
    assert _hook_entries(cfg) == []


def test_profiling_and_benchmark_recipes_pin_a_single_job():
    """They are timed as one job. Read as text, not composed: every one that sets cluster values
    of its own pins chain_jobs there, and the others inherit from one that does."""
    profiling = REPO / "configs" / "experiments" / "janelia" / "legacy" / "profiling"
    recipes = [p for p in sorted(profiling.rglob("*.yaml")) if re.search(r"^clusters:", p.read_text(), re.M)]
    recipes.append(REPO / "configs" / "benchmarks" / "janelia" / "benchmark_training_base_4d.yaml")
    assert len(recipes) > 30  # the search finds them
    # the top-level clusters block holds a line "  chain_jobs: 1"
    pinned = re.compile(r"^clusters:[^\n]*\n(?:(?:[ \t]+[^\n]*|[ \t]*)\n)*?  chain_jobs: 1\b", re.M)
    assert [str(p.relative_to(REPO)) for p in recipes if not pinned.search(p.read_text())] == []


def test_evaluation_recipe_neither_chains_nor_checkpoints():
    cfg = _compose(f"{SAM2}/eval/eval_heldout_lr2e-4_ep7")
    assert cfg.clusters.launcher_type == "lsf" and cfg.job_type == "test"
    assert _minutes(cfg.clusters.timelimit) == 30
    assert cfg.clusters.chain_jobs == 1
    assert _hook_entries(cfg) == []
    assert cfg.paths.resume_checkpointdir is None


# ---------------------------------------------- the cluster interval on the hook --
def _recipe_like(job_type="train", cluster_interval="1h", **hook) -> DictConfig:
    return OmegaConf.create(
        {
            "job_type": job_type,
            "clusters": {"checkpoint_time_interval": cluster_interval},
            "hooks": {
                "hooks_list": [
                    {"name": "periodic_checkpointer", "file_prefix": "latest_model", "backend": "TORCHTITAN", **hook}
                ]
            },
        }
    )


def test_a_hook_without_time_interval_takes_the_cluster_interval(tmp_path):
    assert _wall_clock_interval(_checkpoint_hook(_recipe_like(), tmp_path)) == 3600


def test_a_hook_time_interval_wins_over_the_cluster_interval(tmp_path):
    assert _wall_clock_interval(_checkpoint_hook(_recipe_like(time_interval="5m"), tmp_path)) == 300


def test_an_explicit_null_time_interval_turns_wall_clock_saves_off(tmp_path):
    assert _wall_clock_interval(_checkpoint_hook(_recipe_like(time_interval=None), tmp_path)) is None


def test_a_cluster_without_an_interval_leaves_the_hook_on_its_own_cadence(tmp_path):
    assert _wall_clock_interval(_checkpoint_hook(_recipe_like(cluster_interval=None), tmp_path)) is None


@pytest.mark.parametrize("job_type", ["test", "predict"])
def test_evaluation_and_inference_never_take_the_cluster_interval(tmp_path, job_type):
    assert _wall_clock_interval(_checkpoint_hook(_recipe_like(job_type=job_type), tmp_path)) is None
