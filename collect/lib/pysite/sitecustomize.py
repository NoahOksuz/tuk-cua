"""cua22 container-labelling shim.

Only the cua22 workers put this directory on PYTHONPATH (together with CUA22_CONTAINER_LABELS), so that every
container the OSWorld docker provider creates carries labels such as ``cua22.run`` / ``cua22.machine`` /
``cua22.worker`` / ``cua22.batch``. drain.sh and the workers then remove exactly "our" containers by label and
never by image name or `docker ps` heuristics. No OSWorld file is modified: the docker SDK's
``ContainerCollection.create`` is wrapped lazily, right after ``docker.models.containers`` is first imported.

Inert unless CUA22_CONTAINER_LABELS is set. Any failure in here is swallowed: labelling must never break a run.
"""
import os
import sys

_RAW = os.environ.get("CUA22_CONTAINER_LABELS", "")
_TARGET = "docker.models.containers"


def _parse(raw):
    out = {}
    for part in raw.split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            if k.strip():
                out[k.strip()] = v.strip()
    return out


def patch_module(mod, labels=None):
    """Wrap ContainerCollection.create so it merges our labels (ours win on conflict)."""
    labels = _parse(_RAW) if labels is None else labels
    cls = getattr(mod, "ContainerCollection", None)
    if cls is None or getattr(cls, "_cua22_labelled", False) or not labels:
        return False
    orig = cls.create

    def create(self, image, command=None, **kwargs):
        lab = kwargs.get("labels")
        if isinstance(lab, (list, tuple)):
            lab = {str(k): "" for k in lab}
        merged = dict(lab or {})
        merged.update(labels)
        kwargs["labels"] = merged
        return orig(self, image, command, **kwargs)

    create.__wrapped__ = orig
    cls.create = create
    cls._cua22_labelled = True
    return True


def _install():
    if not _RAW:
        return
    if _TARGET in sys.modules:
        patch_module(sys.modules[_TARGET])
        return
    import importlib.abc
    import importlib.machinery

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != _TARGET:
                return None
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
                return None
            loader = spec.loader
            orig_exec = loader.exec_module

            def exec_module(module, _orig=orig_exec):
                _orig(module)
                try:
                    patch_module(module)
                except Exception:
                    pass

            try:
                loader.exec_module = exec_module
            except Exception:
                return None
            return spec

    sys.meta_path.insert(0, _Finder())


try:
    _install()
except Exception:  # never break the interpreter start
    pass
