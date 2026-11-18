"""Практическое занятие 7: NumPy, Numba и ProcessPoolExecutor.

Исходные единицы работы находятся в variant_4.py.  Запуск:
    python variant_4_optimized.py --test
    python benchmark.py
"""

from concurrent.futures import ProcessPoolExecutor
import math
import multiprocessing as mp
import unittest
from typing import Iterable

import numpy as np

try:
    import numba
    from numba import njit, prange
except ImportError as exc:  # pragma: no cover - сообщение для запуска без зависимости
    raise RuntimeError("Для этого файла нужен пакет numba") from exc

from variant_4 import conv1d as baseline_conv1d
from variant_4 import conv2d as baseline_conv2d
from variant_4 import make_workload, run_baseline, summarize

TINY_SIZE = 4


def _arrays(workload):
    signal, k1, image, k2 = workload
    return (np.ascontiguousarray(signal, dtype=np.float64),
            np.ascontiguousarray(k1, dtype=np.float64),
            np.ascontiguousarray(image, dtype=np.float64),
            np.ascontiguousarray(k2, dtype=np.float64))


def numpy_core(signal, kernel1, image, kernel2):
    """Векторизованная cross-correlation, совпадающая с baseline."""
    signal_windows = np.lib.stride_tricks.sliding_window_view(
        signal, kernel1.size
    )
    image_windows = np.lib.stride_tricks.sliding_window_view(
        image, kernel2.shape
    )
    conv1 = signal_windows @ kernel1
    conv2 = np.einsum("ijab,ab->ij", image_windows, kernel2,
                      optimize=True)
    return conv1, conv2


@njit(cache=False)
def numba_core(signal, kernel1, image, kernel2):
    n = signal.size - kernel1.size + 1
    h = image.shape[0] - kernel2.shape[0] + 1
    w = image.shape[1] - kernel2.shape[1] + 1
    conv1 = np.empty(n, dtype=np.float64)
    conv2 = np.empty((h, w), dtype=np.float64)
    for i in range(n):
        value = 0.0
        for j in range(kernel1.size):
            value += signal[i + j] * kernel1[j]
        conv1[i] = value
    for i in range(h):
        for j in range(w):
            value = 0.0
            for di in range(kernel2.shape[0]):
                for dj in range(kernel2.shape[1]):
                    value += image[i + di, j + dj] * kernel2[di, dj]
            conv2[i, j] = value
    return conv1, conv2


@njit(parallel=True, nogil=True, cache=False)
def numba_parallel_core(signal, kernel1, image, kernel2):
    n = signal.size - kernel1.size + 1
    h = image.shape[0] - kernel2.shape[0] + 1
    w = image.shape[1] - kernel2.shape[1] + 1
    conv1 = np.empty(n, dtype=np.float64)
    conv2 = np.empty((h, w), dtype=np.float64)
    for i in prange(n):
        value = 0.0
        for j in range(kernel1.size):
            value += signal[i + j] * kernel1[j]
        conv1[i] = value
    for i in prange(h):
        for j in range(w):
            value = 0.0
            for di in range(kernel2.shape[0]):
                for dj in range(kernel2.shape[1]):
                    value += image[i + di, j + dj] * kernel2[di, dj]
            conv2[i, j] = value
    return conv1, conv2


def _summary_arrays(outputs):
    return float(np.sum(outputs[0] ** 2)), float(np.sum(outputs[1] ** 2))


def numpy_end_to_end(workload):
    return numpy_core(*_arrays(workload))


def numba_end_to_end(workload):
    return numba_core(*_arrays(workload))


def numba_parallel_end_to_end(workload, workers=4):
    numba.set_num_threads(workers)
    return numba_parallel_core(*_arrays(workload))


def _process_chunk(payload):
    """Верхнеуровневая функция для Windows spawn.

    Каждый процесс получает независимые куски выходных строк, поэтому общих
    записей нет. Это намеренно простой процессный baseline с Python-циклами.
    """
    signal, kernel1, image, kernel2, signal_start, signal_stop, image_start, image_stop = payload
    signal_result = baseline_conv1d(signal, kernel1)
    image_result = baseline_conv2d(image, kernel2)
    return signal_result, image_result, signal_start, image_start


def process_core(workload, workers=4):
    signal, kernel1, image, kernel2 = workload
    signal_output = len(signal) - len(kernel1) + 1
    image_output = len(image) - len(kernel2) + 1
    workers = max(1, min(int(workers), signal_output, image_output))
    signal_starts = np.linspace(0, signal_output, workers + 1, dtype=int)
    image_starts = np.linspace(0, image_output, workers + 1, dtype=int)
    payloads = []
    for start, stop, image_start, image_stop in zip(
            signal_starts[:-1], signal_starts[1:],
            image_starts[:-1], image_starts[1:]):
        payloads.append((signal[int(start):int(stop) + len(kernel1) - 1],
                         kernel1,
                         image[int(image_start):int(image_stop) + len(kernel2) - 1],
                         kernel2, 0, int(stop - start), 0,
                         int(image_stop - image_start)))
    with ProcessPoolExecutor(max_workers=workers,
                             mp_context=mp.get_context("spawn")) as pool:
        results = list(pool.map(_process_chunk, payloads))
    conv1 = np.concatenate([result for result, _, _, _ in results])
    conv2 = np.concatenate([image_result for _, image_result, _, _ in results], axis=0)
    return conv1, conv2


def process_end_to_end(workload, workers=4):
    return process_core(workload, workers)


def baseline_end_to_end(workload):
    return run_baseline(workload)


def run_model(model, workload, workers=4):
    if model == "baseline":
        return baseline_end_to_end(workload)
    if model == "numpy":
        return numpy_end_to_end(workload)
    if model == "numba":
        return numba_end_to_end(workload)
    if model == "numba_parallel":
        return numba_parallel_end_to_end(workload, workers)
    if model == "processes":
        return process_end_to_end(workload, workers)
    raise ValueError(f"Неизвестная модель: {model}")


def ensure_valid_size(size):
    if not isinstance(size, int) or size < 3:
        raise ValueError("size должен быть целым числом не меньше 3")


def warm_numba(workload):
    arrays = _arrays(workload)
    numba_core(*arrays)
    numba_parallel_core(*arrays)


def equivalent(actual, expected, rtol=1e-11, atol=1e-10):
    return all(np.allclose(a, e, rtol=rtol, atol=atol)
               for a, e in zip(actual, expected))


class CorrectnessTests(unittest.TestCase):
    def assert_same(self, actual, expected):
        self.assertTrue(equivalent(actual, expected))

    def test_all_models_match_baseline(self):
        for size in (TINY_SIZE, 100, 200):
            workload = make_workload(size)
            expected = run_baseline(workload)
            self.assert_same(numpy_end_to_end(workload), expected)
            self.assert_same(numba_end_to_end(workload), expected)
            self.assert_same(numba_parallel_end_to_end(workload, 1), expected)
            self.assert_same(numba_parallel_end_to_end(workload, 4), expected)
            self.assert_same(process_end_to_end(workload, 2), expected)

    def test_repeatability(self):
        workload = make_workload(100)
        expected = run_baseline(workload)
        for _ in range(3):
            self.assert_same(numpy_end_to_end(workload), expected)
            self.assert_same(numba_end_to_end(workload), expected)
            self.assert_same(numba_parallel_end_to_end(workload, 4), expected)

    def test_boundary_and_types(self):
        signal = [1.0, 2.0, 3.0]
        kernel1 = [2.0]
        image = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
        kernel2 = [[1.0]]
        expected = (baseline_conv1d(signal, kernel1),
                    baseline_conv2d(image, kernel2))
        workload = (signal, kernel1, image, kernel2)
        self.assert_same(numpy_end_to_end(workload), expected)
        self.assert_same(numba_end_to_end(workload), expected)
        self.assertEqual(numpy_end_to_end(workload)[0].dtype, np.float64)
        with self.assertRaises(ValueError):
            ensure_valid_size(2)


def main():
    import argparse
    import time
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--model", choices=("baseline", "numpy", "numba",
                                              "numba_parallel", "processes"),
                        default="numpy")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.test:
        import unittest
        unittest.main(argv=["variant_4_optimized.py"], verbosity=2)
        return
    for size in (4, 100, 200, 400):
        workload = make_workload(size)
        start = time.perf_counter()
        outputs = run_model(args.model, workload, args.workers)
        print(f"size={size:<6} {summarize(outputs)}  "
              f"time={time.perf_counter() - start:.4f}s")


if __name__ == "__main__":
    mp.freeze_support()
    main()
