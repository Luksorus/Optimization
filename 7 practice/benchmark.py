"""Получение таблиц практики 7.

Запуск с установленными зависимостями:
    python benchmark.py
"""

import gc
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import time
import tracemalloc

import numpy as np
import numba

from variant_4 import SIZES, TINY, make_workload, run_baseline, summarize
from variant_4_optimized import (equivalent, numpy_core, numba_core,
                                  numba_parallel_core, process_core, _arrays,
                                  run_model)

ROOT = Path(__file__).resolve().parent
REPEATS = 5
MODELS = ("baseline", "numpy", "numba", "numba_parallel", "processes")
SIZES_ALL = [TINY, *SIZES]


def result_arrays(outputs):
    return tuple(np.asarray(value, dtype=np.float64) for value in outputs)


def measure(model, workload, mode, workers=4, repeats=REPEATS):
    if mode == "core":
        arrays = _arrays(workload)
        if model == "baseline":
            call = lambda: run_baseline(arrays)
        elif model == "numpy":
            call = lambda: numpy_core(*arrays)
        elif model == "numba":
            call = lambda: numba_core(*arrays)
        elif model == "numba_parallel":
            call = lambda: numba_parallel_core(*arrays)
        else:
            call = lambda: process_core(arrays, workers)
    else:
        call = lambda: run_model(model, workload, workers)
    # Прогрев исключается из таблицы. Numba warm-режим прогревается заранее.
    call()
    samples = []
    for _ in range(repeats):
        gc.collect()
        start = time.perf_counter()
        output = call()
        elapsed = time.perf_counter() - start
        samples.append(elapsed)
    gc.collect()
    tracemalloc.start()
    call()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return dict(median_s=statistics.median(samples), min_s=min(samples),
                max_s=max(samples), peak_bytes=int(peak),
                samples_s=samples)


def cold_numba(workload, parallel=False):
    arrays = _arrays(workload)
    start = time.perf_counter()
    if parallel:
        numba_parallel_core(*arrays)
    else:
        numba_core(*arrays)
    return time.perf_counter() - start


def main():
    environment = dict(
        python=sys.version,
        numpy=np.__version__,
        numba=numba.__version__,
        numba_threads=numba.get_num_threads(),
        platform=platform.platform(),
        processor=platform.processor(),
        logical_processors=os.cpu_count(),
        repeats=REPEATS,
        sizes=SIZES_ALL,
    )
    data = dict(environment=environment, rows=[], cold_warm=[], correctness=[],
                negative_case={})
    tiny_workload = make_workload(TINY)
    data["cold_warm"] = [
        dict(model="numba", mode="cold", size=TINY,
             time_s=cold_numba(tiny_workload)),
        dict(model="numba_parallel", mode="cold", size=TINY,
             time_s=cold_numba(tiny_workload, parallel=True)),
    ]
    # Confirm warm compilation before timing all sizes.
    arrays = _arrays(tiny_workload)
    numba_core(*arrays)
    numba_parallel_core(*arrays)
    for size in SIZES_ALL:
        workload = make_workload(size)
        expected = result_arrays(run_baseline(workload))
        for model in MODELS:
            repeats = 3 if size == max(SIZES_ALL) and model == "baseline" else REPEATS
            for mode in ("core", "end_to_end"):
                row = measure(model, workload, mode, workers=4, repeats=repeats)
                if mode == "core":
                    arrays = _arrays(workload)
                    if model == "baseline":
                        actual = result_arrays(run_baseline(arrays))
                    elif model == "numpy":
                        actual = result_arrays(numpy_core(*arrays))
                    elif model == "numba":
                        actual = result_arrays(numba_core(*arrays))
                    elif model == "numba_parallel":
                        actual = result_arrays(numba_parallel_core(*arrays))
                    else:
                        actual = result_arrays(process_core(arrays, 4))
                else:
                    actual = result_arrays(run_model(model, workload, 4))
                assert equivalent(actual, expected), (size, model, mode)
                data["rows"].append(dict(size=size, model=model, mode=mode,
                                         workers=4, **row))
        # Correctness on complete outputs is recorded for every required size.
        data["correctness"].append(dict(size=size, all_models=True,
                                         atol=1e-10, rtol=1e-11))
        (ROOT / "benchmark_results.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"size={size} complete", flush=True)
    tiny_rows = [r for r in data["rows"] if r["size"] == TINY and r["mode"] == "end_to_end"]
    baseline_time = next(r["median_s"] for r in tiny_rows if r["model"] == "baseline")
    data["negative_case"] = dict(
        size=TINY,
        explanation="Векторизация и запуск пула не окупаются на четырёх элементах.",
        rows=[dict(model=r["model"], median_s=r["median_s"],
                   speedup=baseline_time / r["median_s"])
              for r in tiny_rows],
    )
    (ROOT / "benchmark_results.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("benchmark_results.json written")


if __name__ == "__main__":
    main()
