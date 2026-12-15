"""manager.launch_job: the bsub flags each LSF queue takes, and command-line overrides reaching the runner."""

import copy
import shlex
from types import SimpleNamespace

import pytest
from omegaconf import open_dict

import cell_observatory_platform.manager as manager


def _launch(config, monkeypatch, tmp_path, run_config_name="configs/tests.yaml", **clusters):
    """Run launch_job with the submission stubbed out; return the submitted command."""
    cfg = copy.deepcopy(config)
    with open_dict(cfg):
        cfg.paths.data_path = str(tmp_path)
        cfg.paths.outdir = str(tmp_path / "out")
        cfg.paths.apptainer_image = str(tmp_path / "image.sif")
        cfg.paths.docker_image = None
        # env-backed in configs/paths/*.yaml; set here so the test needs no environment
        cfg.paths.server_folder_path = str(tmp_path)
        cfg.paths.database_sandbox = str(tmp_path / "snapshot.tar.zst")
        cfg.paths.postgres_image = str(tmp_path / "postgres.sif")
        for key, value in clusters.items():
            cfg.clusters[key] = value

    monkeypatch.setattr(
        manager,
        "get_container_info",
        lambda: {"container_type": "apptainer", "container_details": {}, "ide_type": None},
    )
    monkeypatch.setattr(manager, "set_env_from_cfg", lambda cfg: None)
    monkeypatch.setattr(manager, "enable_profiling", lambda cfg: None)
    submitted = []
    monkeypatch.setattr(manager, "call", lambda cmd, shell: submitted.extend(cmd))
    monkeypatch.setattr(manager.subprocess, "run", lambda cmd, shell, check: submitted.append(cmd))

    manager.launch_job(cfg, run_config_name=run_config_name)
    assert len(submitted) == 1
    return submitted[0]


def _lsf(config, monkeypatch, tmp_path, partition, worker_nodes=1):
    return _launch(
        config,
        monkeypatch,
        tmp_path,
        launcher_type="lsf",
        partition=partition,
        worker_nodes=worker_nodes,
        cpus_per_worker=48,
        gpus_per_worker=4,
        batch_size=worker_nodes * 4,
        multijob_submission=False,
        chain_jobs=1,
    )


def test_single_node_lsf_queue_gets_no_span_or_app(config, monkeypatch, tmp_path):
    cmd = _lsf(config, monkeypatch, tmp_path, "gpu_l4")
    assert cmd.startswith("bsub ")
    assert "-q gpu_l4" in cmd
    assert "span[" not in cmd
    assert "-app" not in cmd


@pytest.mark.parametrize("worker_nodes", [1, 2])
def test_parallel_lsf_queue_gets_span_and_its_app_profile(config, monkeypatch, tmp_path, worker_nodes):
    cmd = _lsf(config, monkeypatch, tmp_path, "gpu_a100_parallel", worker_nodes)
    assert f"-n {48 * worker_nodes}" in cmd
    assert '-R "span[ptile=48]"' in cmd
    assert "-app parallel-48" in cmd


def test_multi_node_job_on_a_single_node_queue_is_refused(config, monkeypatch, tmp_path):
    with pytest.raises(AssertionError, match="_parallel queue"):
        _lsf(config, monkeypatch, tmp_path, "gpu_b300", worker_nodes=2)


def test_command_line_overrides_reach_the_runner(config, monkeypatch, tmp_path):
    hydra_cfg = SimpleNamespace(
        job=SimpleNamespace(config_name="tests"),
        overrides=SimpleNamespace(task=["clusters.batch_size=8", "+experiment.tag=abc"]),
    )
    monkeypatch.setattr(manager, "HydraConfig", SimpleNamespace(get=lambda: hydra_cfg))

    cmd = _launch(config, monkeypatch, tmp_path, run_config_name=None, launcher_type="local")

    words = shlex.split(cmd)
    task = words[words.index("-t") + 1]
    assert task.endswith("--config-name tests clusters.batch_size=8 +experiment.tag=abc")
