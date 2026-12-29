"""Public planning and inference API. The model always runs in a fresh worker."""
from pathlib import Path
from types import SimpleNamespace


def _request(input_json, *, root=None, seeds=None, backend="auto", device=0,
             checkpoint=None, output=None, plan_only=False, runtime=None):
    from .cli import execute

    def path(value):
        return None if value is None else Path(value)

    if seeds is not None:
        if not isinstance(seeds, (tuple, list)) or len(seeds)!=2 or any(type(x) is not int for x in seeds):
            raise ValueError("seeds must be a pair of integers")
        seeds=",".join(map(str,seeds))
    args=SimpleNamespace(input=Path(input_json),root=path(root),seeds=seeds,
        backend=backend,device=str(device),checkpoint=path(checkpoint),output=path(output),
        plan=plan_only,runtime=path(runtime) or Path(__file__).resolve().parents[1])
    return execute(args)


def plan(input_json, *, root=None, seeds=None, backend="auto", runtime=None):
    """Inspect the input and native feature plan without weights or a GPU."""
    return _request(input_json,root=root,seeds=seeds,backend=backend,plan_only=True,runtime=runtime)


def predict(input_json, *, checkpoint, output, root=None, seeds=None, backend="auto",
            device=0, runtime=None):
    """Produce two seeds in a fresh directory. Return the run receipt or raise."""
    return _request(input_json,root=root,seeds=seeds,backend=backend,device=device,
                    checkpoint=checkpoint,output=output,runtime=runtime)
