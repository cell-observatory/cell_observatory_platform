"""Shared memory of one cluster job: named for the job, and removed without touching other jobs'."""

import uuid
from multiprocessing import resource_tracker, shared_memory
from pathlib import Path

import pytest

from cell_observatory_platform.data.datasets.buffers import HostMemoryBuffer
from cell_observatory_platform.utils.cleanup import unlink_shared_memory


def _segment(name):
    shm = shared_memory.SharedMemory(name=name, create=True, size=64)
    resource_tracker.unregister(shm._name, "shared_memory")  # only the test removes it
    shm.close()
    return Path("/dev/shm") / name


@pytest.fixture
def job():
    tag = uuid.uuid4().hex[:8]
    made = []
    yield tag, made
    for path in made:
        path.unlink(missing_ok=True)


def test_host_buffer_is_named_for_its_job(monkeypatch):
    buffer_class = HostMemoryBuffer.__ray_metadata__.modified_class
    names = []
    for prefix in ("psm_42_", None):
        if prefix:
            monkeypatch.setenv("COD_SHM_PREFIX", prefix)
        else:
            monkeypatch.delenv("COD_SHM_PREFIX")
        buffer = buffer_class(numa_node=0, name="b", capacity=2, input_shape=(4,), batch_size=1, pin_numa_node=False)
        names.append(buffer.name)
        buffer._cleanup()
    assert names[0].startswith("psm_42_")
    assert names[1].startswith("psm_") and not names[1].startswith("psm_42_")


def test_cleanup_removes_only_this_jobs_segments(monkeypatch, job):
    tag, made = job
    mine = _segment(f"psm_{tag}_a")
    # another job whose id starts with this one's, an untagged segment, and NCCL's leftovers
    others = [_segment(f"psm_{tag}0_b"), _segment(f"psm_x{tag}")]
    nccl = Path(f"/dev/shm/nccl-{tag}")
    nccl.touch()
    made += [mine, *others, nccl]

    monkeypatch.setenv("COD_SHM_PREFIX", f"psm_{tag}_")
    assert unlink_shared_memory() == 1

    assert not mine.exists()
    assert all(p.exists() for p in [*others, nccl])
