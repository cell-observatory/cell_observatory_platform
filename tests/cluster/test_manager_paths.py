"""manager.launch_job inside a container must accept configs that leave a path null."""

import copy

from omegaconf import open_dict

import cell_observatory_platform.manager as manager


def test_launch_job_in_container_accepts_null_dotenv_path(config, monkeypatch, tmp_path):
    cfg = copy.deepcopy(config)
    with open_dict(cfg):
        cfg.clusters.launcher_type = "local"
        cfg.paths.dotenv_path = None  # configs/tests.yaml sets this
        cfg.paths.data_path = str(tmp_path)
        cfg.paths.outdir = str(tmp_path / "out")
        cfg.paths.apptainer_image = str(tmp_path / "image.sif")
        cfg.paths.docker_image = None
        # env-backed in configs/paths/*.yaml; set here so the test needs no environment
        cfg.paths.server_folder_path = str(tmp_path)
        cfg.paths.database_sandbox = str(tmp_path / "snapshot.tar.zst")
        cfg.paths.postgres_image = str(tmp_path / "postgres.sif")

    monkeypatch.setattr(
        manager,
        "get_container_info",
        lambda: {"container_type": "apptainer", "container_details": {}, "ide_type": None},
    )
    monkeypatch.setattr(manager, "set_env_from_cfg", lambda cfg: None)
    monkeypatch.setattr(manager, "enable_profiling", lambda cfg: None)
    launched = []
    monkeypatch.setattr(manager, "call", lambda cmd, shell: launched.append(cmd))

    manager.launch_job(cfg, run_config_name="configs/tests.yaml")

    assert len(launched) == 1
    assert "ray_local_cluster.sh" in launched[0][0]
    assert cfg.paths.dotenv_path is None
