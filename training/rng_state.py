"""Random-number state of one training rank, saved with a checkpoint so a resumed run draws
the numbers the interrupted run would have drawn.

A checkpoint holds one ``rng_rank_<k>.json`` per rank with that rank's own state:

* the global Python, NumPy and torch CPU generators,
* the rank's CUDA generator,
* every generator the model or the preprocessor keeps as an attribute, found by walking
  them (``SAM2.rng``, a transform's ``torch.Generator`` / ``random.Random``, a dict of
  per-device generators). Holding the generator is enough; nothing is registered,
* the state of every object on that walk that defines ``rng_state_dict()`` (returning JSON
  values) and ``load_rng_state_dict(state)``. That is the protocol for randomness that is
  not a held generator: ``MaskGenerator`` seeds a new generator from a call counter.

The state is taken at a step boundary: the batch of the next step is fetched but not yet
preprocessed, so no draw of that step is in the state. (An epoch whose batches are used up
has no further boundary: its validation and after_epoch hooks run first.) The state is
applied again at the first step boundary of the resumed run. Guarantee: with an unchanged
config and world size the resumed run continues every one of these streams.
Not covered: draws in other processes (data-loading actors), draws a library makes from
the global generators at times that differ between runs, and nondeterministic kernels.
Nor a draw between an epoch-end save and the next epoch's first step boundary (a
``before_epoch`` hook, starting the data loader): the uninterrupted run makes it after the
saved state, the resumed run before the state is applied. Nothing in this repository
draws there today.
"""

import json
import os
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, Union

import numpy as np
import torch

RNG_STATE_VERSION = 1
_PACKAGE = __name__.split(".")[0]
_GENERATORS = (np.random.Generator, np.random.RandomState, torch.Generator, random.Random)
_MAX_DEPTH = 16
# torch.nn.Module bookkeeping that never holds a generator
_MODULE_INTERNALS = ("_parameters", "_buffers", "_non_persistent_buffers_set")
# key types of a dict of generators that a resumed run can create again
_KEY_TYPES = {"device": torch.device, "int": int, "str": str}


def rng_file(rank: int) -> str:
    return f"rng_rank_{int(rank)}.json"


# ------------------------------------------------------------------ encoding --
def _encode(value: Any) -> Any:
    """JSON form of a generator state: arrays and tensors become tagged lists."""
    if isinstance(value, np.ndarray):
        return {"__ndarray__": value.tolist(), "dtype": str(value.dtype)}
    if isinstance(value, torch.Tensor):
        return {"__tensor__": value.tolist(), "dtype": str(value.dtype).replace("torch.", "")}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): _encode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode(v) for v in value]
    return value


def _decode(value: Any) -> Any:
    if isinstance(value, dict):
        if "__ndarray__" in value:
            return np.array(value["__ndarray__"], dtype=value["dtype"])
        if "__tensor__" in value:
            return torch.tensor(value["__tensor__"], dtype=getattr(torch, value["dtype"]))
        return {k: _decode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode(v) for v in value]
    return value


def _kind(gen: Any) -> str:
    if isinstance(gen, np.random.Generator):
        return "numpy_generator"
    if isinstance(gen, np.random.RandomState):
        return "numpy_randomstate"
    return "torch" if isinstance(gen, torch.Generator) else "python"


def _generator_state(gen: Any) -> Dict[str, Any]:
    kind = _kind(gen)
    if kind == "numpy_generator":
        return {"kind": kind, "state": _encode(gen.bit_generator.state)}
    if kind == "numpy_randomstate":
        return {"kind": kind, "state": _encode(gen.get_state(legacy=False))}
    if kind == "torch":
        return {"kind": kind, "device": str(gen.device), "state": _encode(gen.get_state())}
    version, internal, gauss = gen.getstate()
    return {"kind": kind, "state": [version, list(internal), gauss]}


def _set_generator_state(gen: Any, saved: Mapping, name: str) -> None:
    kind = _kind(gen)
    if kind != saved["kind"]:
        raise RuntimeError(
            f"generator {name} is a {kind} generator now but the checkpoint holds a {saved['kind']} one"
        )
    state = _decode(saved["state"])
    if kind == "numpy_generator":
        gen.bit_generator.state = state
    elif kind in ("numpy_randomstate", "torch"):
        gen.set_state(state)
    else:
        gen.setstate((state[0], tuple(state[1]), state[2]))


def _new_generator(saved: Mapping) -> Any:
    """A generator of the saved kind, to receive the saved state."""
    kind = saved["kind"]
    if kind == "torch":
        return torch.Generator(device=saved["device"])
    if kind == "python":
        return random.Random()
    if kind == "numpy_randomstate":
        return np.random.RandomState()
    if kind == "numpy_generator":
        return np.random.Generator(getattr(np.random, saved["state"]["bit_generator"])())
    raise ValueError(f"unknown generator kind {kind!r}")


# --------------------------------------------------------------------- walk --
class _Found:
    """What a walk over the roots met, each by its path from the root."""

    def __init__(self):
        self.generators: Dict[str, Any] = {}  # model.rng, preprocessor.transforms[2]._generators[cuda:0]
        self.dicts: Dict[str, dict] = {}      # every dict on the walk
        self.held: Dict[str, tuple] = {}      # generator path -> (path of the dict that holds it, its key)
        self.stateful: Dict[str, Any] = {}    # objects with rng_state_dict / load_rng_state_dict


def find_generators(roots: Mapping) -> _Found:
    """Walk ``roots`` by attribute: modules, this package's own objects, dicts, lists, tuples."""
    found = _Found()
    seen = set()

    def visit(obj: Any, path: str, depth: int) -> None:
        if isinstance(obj, _GENERATORS):
            found.generators[path] = obj
            return
        if obj is None or depth > _MAX_DEPTH or id(obj) in seen:
            return
        if isinstance(obj, dict):
            seen.add(id(obj))
            found.dicts[path] = obj
            for key, value in obj.items():
                name = f"{path}[{key}]"
                if isinstance(value, _GENERATORS):
                    found.held[name] = (path, key)
                visit(value, name, depth + 1)
            return
        if isinstance(obj, (list, tuple)):
            seen.add(id(obj))
            for i, value in enumerate(obj):
                visit(value, f"{path}[{i}]", depth + 1)
            return
        is_module = isinstance(obj, torch.nn.Module)
        if not is_module and not (
            type(obj).__module__.split(".")[0] == _PACKAGE and hasattr(obj, "__dict__")
        ):
            return
        seen.add(id(obj))
        if callable(getattr(obj, "rng_state_dict", None)) and callable(getattr(obj, "load_rng_state_dict", None)):
            found.stateful[path] = obj
        for name, value in vars(obj).items():
            if is_module and name == "_modules":
                for child_name, child in value.items():
                    visit(child, f"{path}.{child_name}", depth + 1)
            elif not is_module or (name not in _MODULE_INTERNALS and not name.endswith("_hooks")):
                visit(value, f"{path}.{name}", depth + 1)

    for name, root in roots.items():
        visit(root, name, 0)
    return found


# ------------------------------------------------------------ capture/restore --
def capture_rng_state(roots: Mapping) -> Dict[str, Any]:
    """This process's random-number state as a JSON-serializable dict. Draws nothing."""
    version, internal, gauss = random.getstate()
    alg, key, pos, has_gauss, cached_gaussian = np.random.get_state()
    state: Dict[str, Any] = {
        "version": RNG_STATE_VERSION,
        "python": [version, list(internal), gauss],
        "numpy": [alg, _encode(key), int(pos), int(has_gauss), float(cached_gaussian)],
        "torch": _encode(torch.get_rng_state()),
        "cuda": None,
        "local": {},
        "stateful": {},
    }
    if torch.cuda.is_available():
        state["cuda"] = _encode(torch.cuda.get_rng_state(torch.cuda.current_device()))
    found = find_generators(roots)
    for name, gen in found.generators.items():
        saved = _generator_state(gen)
        if name in found.held:
            # a generator kept in a dict may be created on first use (one per device):
            # record where it lives so a resumed run can put it back before that first use
            holder, key = found.held[name]
            key_type = next((n for n, t in _KEY_TYPES.items() if type(key) is t), None)
            if key_type is not None:
                saved["holder"] = holder
                saved["key"] = {"type": key_type, "value": str(key) if key_type == "device" else key}
        state["local"][name] = saved
    for name, obj in found.stateful.items():
        state["stateful"][name] = obj.rng_state_dict()
    return state


def restore_rng_state(state: Mapping, roots: Mapping) -> None:
    """Put this process's generators back to ``state``.

    The generators found now must be the ones the checkpoint names: a generator on only
    one side means the model or the preprocessing changed, and the run stops.
    """
    validate_rng_state(state)
    found = find_generators(roots)
    generators = found.generators
    saved_local = state["local"]
    for name, saved in saved_local.items():
        holder = found.dicts.get(saved.get("holder"))
        if name in generators or holder is None:
            continue
        # created on first use in the original run: create it now, in the same place
        key = _KEY_TYPES[saved["key"]["type"]](saved["key"]["value"])
        generators[name] = holder[key] = _new_generator(saved)
    problems = []
    for what, saved_names, live_names in (
        ("generators", saved_local, generators),
        ("objects with a random state", state["stateful"], found.stateful),
    ):
        missing = sorted(set(saved_names) - set(live_names))
        extra = sorted(set(live_names) - set(saved_names))
        if missing or extra:
            problems.append(f"{what} only in the checkpoint {missing}, only in this run {extra}")
    if problems:
        raise RuntimeError(
            "The random state of this run does not match the checkpoint: " + "; ".join(problems)
            + ". The model or the preprocessing changed since the checkpoint was written, "
            "so its random streams cannot be continued."
        )
    version, internal, gauss = state["python"]
    random.setstate((version, tuple(internal), gauss))
    alg, key, pos, has_gauss, cached_gaussian = state["numpy"]
    np.random.set_state((alg, _decode(key), pos, has_gauss, cached_gaussian))
    torch.set_rng_state(_decode(state["torch"]))
    if state["cuda"] is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("the checkpoint holds a CUDA random-number state but this run has no CUDA device")
        torch.cuda.set_rng_state(_decode(state["cuda"]), torch.cuda.current_device())
    for name, saved in saved_local.items():
        _set_generator_state(generators[name], saved, name)
    for name, obj in found.stateful.items():
        obj.load_rng_state_dict(state["stateful"][name])


def validate_rng_state(state: Any) -> None:
    """Raise ``ValueError`` unless ``state`` is a complete state this version can apply.

    Every generator state is applied to a throwaway generator of its kind, so a damaged
    file is found here, before a checkpoint is chosen, and not after the model was loaded.
    """
    try:
        if not isinstance(state, Mapping) or state.get("version") != RNG_STATE_VERSION:
            raise ValueError(f"not a random-number state of version {RNG_STATE_VERSION}")
        version, internal, gauss = state["python"]
        random.Random().setstate((version, tuple(internal), gauss))
        alg, key, pos, has_gauss, cached_gaussian = state["numpy"]
        np.random.RandomState().set_state((alg, _decode(key), pos, has_gauss, cached_gaussian))
        _check_torch_state("cpu", state["torch"])
        if state["cuda"] is not None:
            _check_torch_state("cuda", state["cuda"])
        for name, saved in state["local"].items():
            if saved["kind"] == "torch":
                _check_torch_state(saved["device"], saved["state"])
            else:
                _set_generator_state(_new_generator(saved), saved, name)
            if "holder" in saved and saved["key"]["type"] not in _KEY_TYPES:
                raise ValueError(f"generator {name}: unknown key type {saved['key']['type']!r}")
        if not isinstance(state["stateful"], Mapping):
            raise ValueError("the 'stateful' entry is not a mapping")
    except Exception as e:  # a missing key, a wrong type or length, a state a generator refuses
        raise ValueError(f"malformed random-number state ({type(e).__name__}: {e})") from e


def _check_torch_state(device: str, encoded: Any) -> None:
    state = _decode(encoded)
    if not isinstance(state, torch.Tensor) or state.dtype != torch.uint8:
        raise ValueError(f"the torch generator state for {device} is not a byte tensor")
    kind = torch.device(device).type
    if kind == "cpu" or (kind == "cuda" and torch.cuda.is_available()):
        # the state layout depends on the device type only, not on its index
        torch.Generator(device=kind).set_state(state)


# ----------------------------------------------------------------------- files --
def write_rng_state(path: Union[str, Path], state: Mapping) -> None:
    """Write atomically and flush to disk (the file is part of a checkpoint)."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f)  # stdlib json: generator states hold integers wider than 64 bits
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_rng_state(path: Union[str, Path]) -> Dict[str, Any]:
    """Read and validate a state file; ``ValueError`` when it is cut short or malformed."""
    try:
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        validate_rng_state(state)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from e
    return state
