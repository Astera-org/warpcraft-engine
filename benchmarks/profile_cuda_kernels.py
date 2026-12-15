#!/usr/bin/env python3
from __future__ import annotations

# Capture the real benchmark loop after its normal warm-up. Kernel activity
# records separate device execution from CPU submission gaps; instrumented
# throughput is diagnostic and never replaces an untraced regression run.
import argparse
from collections import defaultdict
from functools import wraps
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time

import torch


def profile_kernel_workload(workload: str, steps: int, warmup: int, output: Path) -> None:
    source = Path.cwd().resolve()
    sys.path.insert(0, str(source))
    from benchmarks.benchmark_utils import benchmark_git_metadata
    import warpcraft
    assert Path(warpcraft.__file__).resolve().is_relative_to(source)
    if not torch.cuda.is_available():
        raise SystemExit('profile_cuda_kernels needs a CUDA GPU')
    torch.cuda.set_device(0)
    module_name = {'many_rooms':'profile_many_rooms_hotpath',
                   'memory_maze':'benchmark_memory_maze',
                   'diamond':'benchmark_diamond','globo':'benchmark_globo'}[workload]
    benchmark = importlib.import_module('benchmarks.' + module_name)
    factory_name = {'many_rooms':'create_many_rooms','memory_maze':'create_memory_maze',
                    'diamond':'create_diamond_env','globo':'create_globo'}[workload]
    sync_name = '_sync' if workload == 'many_rooms' else 'sync_if_needed'
    original_factory = getattr(benchmark, factory_name)
    original_sync = getattr(benchmark, sync_name)
    profiler = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA])
    environments = []
    sync_count = 0
    timed_start = 0.0
    timed_elapsed = 0.0

    def annotate(name, function):
        @wraps(function)
        def measured(*args, **kwargs):
            with torch.profiler.record_function(name):
                return function(*args, **kwargs)
        return measured

    def create_environment(**kwargs):
        assert kwargs['num_worlds'] == 4096
        environment = original_factory(**kwargs)
        environment.step = annotate('simulation.step', environment.step)
        environment.render = annotate('simulation.render', environment.render)
        environments.append(environment)
        return environment

    def synchronize(*args):
        nonlocal sync_count, timed_start, timed_elapsed
        original_sync(*args)
        sync_count += 1
        if sync_count == 1:
            profiler.start()
            timed_start = time.perf_counter()
        elif sync_count == 2:
            timed_elapsed = time.perf_counter() - timed_start
            profiler.stop()
        else:
            raise AssertionError('Unexpected benchmark synchronization boundary')

    setattr(benchmark, factory_name, create_environment)
    setattr(benchmark, sync_name, synchronize)
    try:
        if workload == 'many_rooms':
            metrics = benchmark.run_profile(num_worlds=4096, num_steps=steps,
                warmup_steps=warmup, gpu_id=0, rand_seed=123,
                render_width=32, render_height=32, track_shifts=False)
        elif workload == 'memory_maze':
            metrics = benchmark.run_once(maze_size=9, num_worlds=4096, num_steps=steps,
                warmup_steps=warmup, exec_mode=1, gpu_id=0, rand_seed=42,
                render_width=32, render_height=32)
        else:
            original_argv = sys.argv
            sys.argv = [benchmark.__file__,'--num-worlds','4096','--num-steps',str(steps),
                '--warmup-steps',str(warmup),'--exec-mode','1','--gpu-id','0',
                '--rand-seed','123','--world-seed',('42' if workload=='diamond' else '17'),
                '--render-width','32','--render-height','32','--render-every','1']
            try:
                benchmark.main()
            finally:
                sys.argv = original_argv
            metrics = {'env_steps_per_second':4096*steps/timed_elapsed}
        assert sync_count == 2
        output.parent.mkdir(parents=True, exist_ok=True)
        trace_path = output.with_suffix('.trace.json')
        assert not trace_path.exists(), trace_path
        profiler.export_chrome_trace(str(trace_path))
        events = json.loads(trace_path.read_text())['traceEvents']
        categories = {}
        for category in ('kernel', 'cuda_runtime', 'cuda_driver', 'user_annotation'):
            grouped = defaultdict(lambda: {'calls': 0, 'total_us': 0.0})
            for event in events:
                if event.get('cat') == category and event.get('ph') == 'X':
                    row = grouped[event['name']]
                    row['calls'] += 1
                    row['total_us'] += event['dur']
            categories[category] = sorted(
                [dict(name=name, calls=row['calls'], total_ms=row['total_us']/1000,
                      mean_us=row['total_us']/row['calls']) for name,row in grouped.items()],
                key=lambda row: row['total_ms'], reverse=True)
        assert categories['kernel'], 'CUDA kernel activities were not captured'
        git_metadata = benchmark_git_metadata()
        result = dict(workload=workload, num_worlds=4096, num_steps=steps,
            warmup_steps=warmup, render_every=1, source=str(source),
            commit=git_metadata['git_commit'],
            worktree_dirty=git_metadata['git_worktree_dirty'] == '1',
            gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
            harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            trace_sha256=hashlib.sha256(trace_path.read_bytes()).hexdigest(),
            diagnostic_m_sps=metrics['env_steps_per_second']/1_000_000,
            categories=categories)
        output.with_suffix('.summary.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({**result,'categories':{k:v[:15] for k,v in categories.items()}},indent=2))
    finally:
        setattr(benchmark, factory_name, original_factory)
        setattr(benchmark, sync_name, original_sync)
        for environment in environments:
            if hasattr(environment, 'close'):
                environment.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--workload', choices=('many_rooms','memory_maze','diamond','globo'), required=True)
    parser.add_argument('--num-worlds', type=int, choices=(4096,), default=4096)
    parser.add_argument('--num-steps', type=int, default=256)
    parser.add_argument('--warmup-steps', type=int, default=16)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    profile_kernel_workload(args.workload,args.num_steps,args.warmup_steps,args.output)


if __name__ == '__main__':
    main()
