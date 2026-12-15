import os
import sys
import getpass
import shutil
from pathlib import Path
from multiprocessing import shared_memory

SCRATCH_DIR = Path("/scratch")
SHM_DIR = Path("/dev/shm")
PREFIXES = ("psm_",)
PATH_ONLY_PREFIXES = ("nccl-",)

def unlink_shared_memory() -> int:
    euid = os.geteuid()
    removed = 0
    prefixes, path_only_prefixes = PREFIXES, PATH_ONLY_PREFIXES
    # A cluster job names its segments COD_SHM_PREFIX (psm_<job id>_): remove only those,
    # since the user's other jobs on the node may still be using theirs.
    job_prefix = os.environ.get("COD_SHM_PREFIX")
    if job_prefix:
        prefixes, path_only_prefixes = (job_prefix,), ()

    if not SHM_DIR.is_dir():
        return 0

    for p in SHM_DIR.iterdir():
        name = p.name
        if any(name.startswith(pref) for pref in path_only_prefixes):
            try:
                if p.stat().st_uid != euid:
                    continue
            except (FileNotFoundError, OSError):
                continue
            try:
                p.unlink()
                removed += 1
            except (FileNotFoundError, PermissionError, OSError):
                pass
            continue

        if not any(name.startswith(pref) for pref in prefixes):
            continue

        # try:
        #     st = p.stat()
        # except FileNotFoundError:
        #     continue

        # if st.st_uid != euid:
        #     continue

        try:
            shm = shared_memory.SharedMemory(name=name)
        except FileNotFoundError:
            print(f"Shared memory {name} not found when attempting to unlink.")
            continue
        except PermissionError:
            print(f"Permission denied when attempting to access shared memory {name}.")
            continue

        try:
            shm.close()
        except Exception:
            pass
        try:
            shm.unlink()
            removed += 1
        except FileNotFoundError:
            print(f"Shared memory {name} not found when attempting to unlink.")
            pass
        except PermissionError:
            print(f"Permission denied when attempting to access shared memory {name}.")
            pass

    return removed


def clean_all_user_shm() -> int:
    if not SHM_DIR.is_dir():
        return 0
    euid = os.geteuid()
    removed = 0
    for p in list(SHM_DIR.iterdir()):
        try:
            if p.stat().st_uid != euid:
                continue
        except (FileNotFoundError, OSError):
            continue
        try:
            p.unlink()
            removed += 1
        except (FileNotFoundError, PermissionError, OSError):
            pass
    return removed

def clean_scratch_directory() -> int:
    removed = 0
    euid = os.geteuid()
    for item in SCRATCH_DIR.iterdir():
        try:
            if item.stat().st_uid == euid:
                if item.is_dir():
                    shutil.rmtree(item)
                else:
                    item.unlink()
                removed += 1
        except Exception:
            pass
    return removed

if __name__ == "__main__":
    unlink_shared_memory()
    clean_scratch_directory()
    sys.exit(0)