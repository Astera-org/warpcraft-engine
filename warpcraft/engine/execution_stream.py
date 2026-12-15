from __future__ import annotations

# Public simulation calls join the caller's Torch work to the environment's
# capturable Warp/Torch stream. Dependencies use stream events, and ownership
# remains with the environment. Keep decorators importable without Warp so
# lightweight API discovery does not initialize the simulation runtime.
from functools import wraps
from typing import Any, Callable, Concatenate, ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")

def on_execution_stream(function: Callable[Concatenate[Any, P], R]) -> Callable[Concatenate[Any, P], R]:
    # Each environment owns a capturable nonblocking stream. Events connect it
    # to the caller's Torch stream, and both libraries enqueue onto that same
    # stream inside the call. CUDA's legacy stream zero cannot be captured.
    @wraps(function)
    def wrapped(environment: Any, *args: P.args, **kwargs: P.kwargs) -> R:
        environment._require_open()
        if environment.exec_mode == 0:
            return function(environment, *args, **kwargs)
        import torch
        import warp as wp
        device_index = environment.torch_device.index
        caller_device = torch.cuda.current_device()
        caller = torch.cuda.current_stream(device_index)
        execution = environment.execution_torch_stream
        switching = caller.cuda_stream != execution.cuda_stream
        # Nested public calls already share both library streams. Re-entering
        # Torch's generic stream context repeats device discovery in every
        # reset phase even though no stream transition is needed.
        if (not switching and caller_device == device_index
                and wp.get_device() == environment.execution_stream.device
                and wp.get_stream(environment.device) == environment.execution_stream):
            return function(environment, *args, **kwargs)
        if switching:
            # The environment owns the handshake events; each wait refers to
            # the latest record without allocating another event per call.
            environment.caller_work_ready.record(caller)
            execution.wait_event(environment.caller_work_ready)
        torch.cuda.set_stream(execution)
        try:
            with wp.ScopedStream(environment.execution_stream):
                return function(environment, *args, **kwargs)
        finally:
            try:
                if switching:
                    environment.simulation_work_ready.record(execution)
                    caller.wait_event(environment.simulation_work_ready)
            finally:
                torch.cuda.set_stream(caller)
                if caller_device != device_index:
                    torch.cuda.set_device(caller_device)
    return wrapped


def create_on_execution_stream(function: Callable[P, R]) -> Callable[P, R]:
    # Construction includes environment-owned generation after runtime
    # allocation. Keep that entire factory on one stream as well; serial CPU
    # authoring remains outside the live simulation contract.
    @wraps(function)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
        if int(kwargs.get('exec_mode', 0)) != 1:
            return function(*args, **kwargs)
        import torch
        import warp as wp
        if not wp.is_cuda_available():
            raise RuntimeError('exec_mode=1 requires CUDA Warp support on this machine')
        device = f"cuda:{int(kwargs.get('gpu_id', 0))}"
        stream = wp.Stream(device)
        execution = wp.stream_to_torch(stream)
        caller = torch.cuda.current_stream(device)
        execution.wait_stream(caller)
        try:
            with torch.cuda.stream(execution), wp.ScopedStream(stream):
                return function(*args, **kwargs)
        finally:
            caller.wait_stream(execution)
    return wrapped
