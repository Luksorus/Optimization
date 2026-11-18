# Практическое занятие 7

## Векторизация вычислений NumPy и JIT-компиляция Numba

**Дисциплина:** Оптимизация программного кода  
**Вариант:** 4  
**Дата:** 18 ноября 2026 года

## 1. Цель работы

Сравнить чистый Python, NumPy, Numba, параллельный `prange` и `ProcessPoolExecutor` для одномерной и двумерной cross-correlation. Проверить влияние представления данных, стоимости компиляции Numba, числа потоков, памяти и размера входа.

Исходный файл [variant_4.py](variant_4.py) сохранён без изменений. Реализации находятся в [variant_4_optimized.py](variant_4_optimized.py), измерения — в [benchmark.py](benchmark.py), графики строит [graf.py](graf.py).

## 2. Анализ baseline

`make_workload(N)` создаёт сигнал длиной `8N`, ядро длиной 5, изображение `N × N` и ядро Собеля `3 × 3`. `conv1d` вычисляет valid cross-correlation, а `conv2d` выполняет valid cross-correlation по изображению. `summarize` считает суммы квадратов выходов.

Для одномерной свёртки сложность равна `O(8N × 5)`, то есть `O(N)`. Для двумерной части сложность равна `O((N-2)^2 × 9)`, то есть `O(N²)`, и именно она доминирует при росте N. Итерации по независимым выходным элементам не записывают общие ячейки, поэтому их можно распределить между потоками Numba или процессами. Суммирование внутри одного элемента является локальной редукцией.

Чистый Python создаёт объектные списки и выполняет вложенные циклы в интерпретаторе. NumPy переносит эти операции в скомпилированные процедуры, но `sliding_window_view` и `einsum` создают представления и промежуточные массивы. Numba компилирует тот же цикл в машинный код и не требует оконного массива. `ProcessPoolExecutor` распределяет куски выходных строк, но платит за создание процессов, сериализацию данных и сбор результатов.

До замеров ожидался такой порядок на больших размерах. Чистый Python должен проигрывать из-за интерпретируемых вложенных циклов, NumPy — выигрывать за счёт библиотечных операций, Numba — выигрывать на компактном цикле без лишних окон, а `prange` — дополнительно ускорять крупные ядра. Процессный вариант должен окупаться только после роста размера, поскольку передача порций и запуск пула имеют фиксированную стоимость. На TINY ожидался отрицательный результат ускоренных подходов из-за постоянных расходов.

## 3. Среда и методика

| Параметр | Значение |
|---|---|
| ОС | `Windows-11-10.0.26200-SP0` |
| Процессор | `Intel64 Family 6 Model 186 Stepping 2, GenuineIntel` |
| Логические процессоры | `20` |
| Python | `3.12.14 (main, Aug 25 2026, 14:01:42) [MSC v.1944 64 bit (AMD64)]` |
| NumPy | `2.5.5` |
| Numba | `0.68.1` |
| Потоки Numba по умолчанию | `20` |
| Повторы | `5` после одного прогрева |
| Размеры | `4, 100, 200, 400, 800, 1200` |

Numba 0.68.1 и NumPy 2.5.5 были установлены в локальную служебную среду, поскольку в основном bundled Python Numba отсутствовал. Измерения запускались обычным Python из PowerShell. Для каждой модели и каждого размера выполнялся один прогрев и затем пять замеров. Для baseline на N=1200 использовалось три повторения, как допускает задание. В таблицах приведены медиана и диапазон min–max.

Режим `core` получает уже подготовленные contiguous `ndarray`. Режим `end-to-end` включает преобразование исходных списков в массивы для NumPy и Numba. Для baseline `end-to-end` использует исходные списки, а `core` — те же числовые данные в ndarray. Поэтому эти две строки baseline показывают также цену доступа к данным разных типов.

Пиковая память измерялась `tracemalloc` отдельным вызовом после временных замеров. Этот измеритель видит Python и NumPy allocations, но может не учитывать внутренние native allocations Numba и BLAS. Поэтому значения Numba следует использовать для сравнения отслеживаемой памяти Python, а не как полный RSS процесса. Для каждого выхода проверялось совпадение с baseline через `np.allclose(rtol=1e-11, atol=1e-10)`.

## 4. Реализация подходов

### Чистый Python

Исходные `conv1d`, `conv2d`, `run_baseline` и `summarize` используются как эталон. Их код не изменён.

### NumPy

`numpy_core` создаёт скользящие окна через `sliding_window_view`. Умножение окон сигнала на ядро выполняется через `@`, а двумерное окно сворачивается `einsum("ijab,ab->ij", ...)`. Это cross-correlation, поэтому порядок коэффициентов совпадает с baseline.

### Numba

`numba_core` содержит тот же набор вложенных циклов под `@njit`. Первый вызов компилирует сигнатуру `float64` массивов. Последующие вызовы работают с машинным кодом. Параллельная версия добавляет `parallel=True`, `nogil=True` и `prange` по независимым выходным строкам и элементам сигнала. Каждая итерация записывает собственный элемент результата, а локальные суммы не разделяются между потоками, поэтому гонок данных нет. Порядок редукции внутри одного элемента одинаков для этой реализации, а сравнение всё равно выполняется с допуском.

### Процессы

`process_core` делит выходные индексы на порции и добавляет halo шириной `kernel_size-1`, чтобы каждый процесс мог вычислить свою границу. Верхнеуровневый `_process_chunk` совместим с Windows `spawn`. Результаты объединяются в порядке порций. Это самостоятельная процессная реализация с Python-циклами, поэтому в её времени видны и вычисления, и IPC, и создание пула.

## 5. Cold и warm для Numba

| Модель | Режим | Размер | Время |
|---|---|---:|---:|
| Numba | cold | 4 | 417.485 мс |
| Numba prange | cold | 4 | 753.917 мс |

Время cold включает компиляцию и подготовку машинного кода. Warm таблицы ниже не включают этот первый вызов. Для `numba_parallel` cold выше из-за отдельной параллельной компиляции и настройки runtime.

![Cold и warm Numba](numba_cold_warm.png)

## 6. Время и speedup

Speedup вычисляется как `S = T_baseline / T_model` в том же режиме. Для `prange` дополнительно приведены `S_numba = T_numba / T_prange` и условная эффективность `E = S_numba / p`, где `p=4`. Для ProcessPoolExecutor скорость ниже учитывает полное создание и закрытие пула.

### Режим core

| N | Модель | Медиана, мс | min–max, мс | Speedup к baseline |
|---:|---|---:|---:|---:|
| 4 | Чистый Python | 0.0492 | 0.0449–0.1155 | 1.00× |
| 4 | NumPy | 0.1759 | 0.1662–0.2003 | 0.28× |
| 4 | Numba | 0.0232 | 0.0195–0.0285 | 2.12× |
| 4 | Numba prange | 0.0893 | 0.0739–0.0923 | 0.55× |
| 4 | ProcessPoolExecutor | 754.5190 | 750.7007–774.0769 | 0.00× |
| 100 | Чистый Python | 28.3606 | 27.6720–30.7239 | 1.00× |
| 100 | NumPy | 0.2639 | 0.2585–0.2792 | 107.47× |
| 100 | Numba | 0.1123 | 0.0804–0.1706 | 252.54× |
| 100 | Numba prange | 0.0647 | 0.0563–0.1101 | 438.34× |
| 100 | ProcessPoolExecutor | 904.3340 | 881.8632–937.5799 | 0.03× |
| 200 | Чистый Python | 164.4320 | 156.5925–172.5455 | 1.00× |
| 200 | NumPy | 0.9200 | 0.8901–1.0970 | 178.73× |
| 200 | Numba | 0.1987 | 0.1877–0.2082 | 827.54× |
| 200 | Numba prange | 0.2916 | 0.1885–0.3739 | 563.90× |
| 200 | ProcessPoolExecutor | 1001.7806 | 999.4340–1065.3562 | 0.16× |
| 400 | Чистый Python | 517.0348 | 489.8650–542.2877 | 1.00× |
| 400 | NumPy | 3.9929 | 3.8087–4.8011 | 129.49× |
| 400 | Numba | 0.8876 | 0.8695–0.9366 | 582.51× |
| 400 | Numba prange | 0.5486 | 0.3769–1.3449 | 942.46× |
| 400 | ProcessPoolExecutor | 1180.3734 | 1174.7890–1386.7548 | 0.44× |
| 800 | Чистый Python | 2081.7249 | 1969.5684–2123.9909 | 1.00× |
| 800 | NumPy | 21.4027 | 14.8646–22.8291 | 97.26× |
| 800 | Numba | 3.5834 | 3.0043–3.9752 | 580.94× |
| 800 | Numba prange | 1.4310 | 1.3266–3.9140 | 1454.73× |
| 800 | ProcessPoolExecutor | 1978.4182 | 1893.0710–2017.7126 | 1.05× |
| 1200 | Чистый Python | 4751.2593 | 4671.1919–4952.3304 | 1.00× |
| 1200 | NumPy | 38.3943 | 36.3206–44.4960 | 123.75× |
| 1200 | Numba | 9.9207 | 8.6904–11.1161 | 478.92× |
| 1200 | Numba prange | 7.2123 | 5.9368–11.5118 | 658.77× |
| 1200 | ProcessPoolExecutor | 3074.8567 | 3025.5690–3117.4301 | 1.55× |

### Режим end-to-end

| N | Модель | Медиана, мс | min–max, мс | Speedup к baseline |
|---:|---|---:|---:|---:|
| 4 | Чистый Python | 0.0260 | 0.0232–0.0359 | 1.00× |
| 4 | NumPy | 0.1757 | 0.1653–0.1957 | 0.15× |
| 4 | Numba | 0.0432 | 0.0314–0.0526 | 0.60× |
| 4 | Numba prange | 0.0704 | 0.0648–0.1256 | 0.37× |
| 4 | ProcessPoolExecutor | 784.9448 | 772.5110–833.3361 | 0.00× |
| 100 | Чистый Python | 7.7431 | 7.7002–8.8704 | 1.00× |
| 100 | NumPy | 0.5302 | 0.4881–0.5735 | 14.60× |
| 100 | Numba | 0.2873 | 0.2836–0.3422 | 26.95× |
| 100 | Numba prange | 0.3392 | 0.3100–0.3546 | 22.83× |
| 100 | ProcessPoolExecutor | 937.4499 | 915.1274–1092.2240 | 0.01× |
| 200 | Чистый Python | 36.6467 | 31.8184–40.0440 | 1.00× |
| 200 | NumPy | 1.6793 | 1.5958–1.7611 | 21.82× |
| 200 | Numba | 0.9662 | 0.9132–0.9964 | 37.93× |
| 200 | Numba prange | 1.0178 | 0.8658–2.6761 | 36.01× |
| 200 | ProcessPoolExecutor | 982.6493 | 961.9549–1115.3295 | 0.04× |
| 400 | Чистый Python | 134.2774 | 130.6883–137.9702 | 1.00× |
| 400 | NumPy | 7.1961 | 6.8563–7.4577 | 18.66× |
| 400 | Numba | 4.0029 | 3.6827–4.1609 | 33.55× |
| 400 | Numba prange | 4.0207 | 3.7070–4.5548 | 33.40× |
| 400 | ProcessPoolExecutor | 1029.8708 | 1023.1801–1086.6419 | 0.13× |
| 800 | Чистый Python | 604.0162 | 534.5152–654.4494 | 1.00× |
| 800 | NumPy | 28.8891 | 27.5432–32.3983 | 20.91× |
| 800 | Numba | 17.3919 | 17.2212–28.9607 | 34.73× |
| 800 | Numba prange | 17.0153 | 14.9440–27.3153 | 35.50× |
| 800 | ProcessPoolExecutor | 1216.7672 | 1189.3542–1245.5038 | 0.50× |
| 1200 | Чистый Python | 1197.8157 | 1194.9129–1203.5466 | 1.00× |
| 1200 | NumPy | 69.2790 | 62.1875–77.3289 | 17.29× |
| 1200 | Numba | 42.2596 | 40.5909–52.1018 | 28.34× |
| 1200 | Numba prange | 41.3694 | 34.6039–46.1672 | 28.95× |
| 1200 | ProcessPoolExecutor | 1430.0614 | 1358.1288–1470.1809 | 0.84× |

На N=1200 в end-to-end режиме NumPy ускорил baseline примерно в 17.29 раза, Numba — в 28.35 раза, prange — в 28.95 раза, процессы — в 0.84 раза. ProcessPoolExecutor в этом запуске не окупился даже на крупнейшем размере, поскольку его Python-циклы и обмен данными дороже, чем один локальный вызов. Это результат данного разбиения и конфигурации, а не универсальное свойство всех процессных реализаций.

![Время и speedup](time_speedup.png)

## 7. Параллелизм Numba и память

| N | Numba core, мс | prange core, мс | Ускорение prange / Numba | E при p=4 |
|---:|---:|---:|---:|---:|
| 4 | 0.0232 | 0.0893 | 0.26× | 0.06 |
| 100 | 0.1123 | 0.0647 | 1.74× | 0.43 |
| 200 | 0.1987 | 0.2916 | 0.68× | 0.17 |
| 400 | 0.8876 | 0.5486 | 1.62× | 0.40 |
| 800 | 3.5834 | 1.4310 | 2.50× | 0.63 |
| 1200 | 9.9207 | 7.2123 | 1.38× | 0.34 |

Для TINY prange медленнее последовательного Numba из-за стоимости планирования. На N=1200 parallel core ускорил Numba примерно в 1.38 раза, эффективность составила около 0.35. Рост эффективности не обязан быть линейным, поскольку ядро очень короткое, одна часть работы одномерная, а память и планировщик ограничивают масштабирование.

| N | Python, КиБ | NumPy, КиБ | Numba, КиБ | prange, КиБ | Процессы, КиБ |
|---:|---:|---:|---:|---:|---:|
| 4 | 1.51 | 7.59 | 1.91 | 1.97 | 51.05 |
| 100 | 339.66 | 847.01 | 166.91 | 166.97 | 514.08 |
| 200 | 1292.29 | 3406.38 | 645.04 | 645.10 | 1947.48 |
| 400 | 5081.94 | 13681.45 | 2538.79 | 2538.85 | 7627.70 |
| 800 | 20539.12 | 54856.45 | 10076.29 | 10076.35 | 30237.18 |
| 1200 | 45664.34 | 123531.45 | 22613.79 | 22613.85 | 67846.43 |

Векторизация создаёт оконные представления и временные структуры, поэтому NumPy использует больше отслеживаемой памяти. Numba не обязан показывать все native allocations в `tracemalloc`, поэтому его строки выглядят ниже полной памяти процесса. Процессы дополнительно имеют память дочерних интерпретаторов, которая не суммируется в `tracemalloc` родительского процесса.

![Память и параллелизм](memory_parallel.png)

## 8. Негативный кейс

TINY равен 4. В end-to-end режиме baseline занимает примерно 0.0260 мс. NumPy занимает 0.1757 мс, Numba 0.0432 мс, prange 0.0704 мс, процессы 784.9448 мс. Speedup соответственно равен 0.148×, 0.602×, 0.369× и 0.00003×.

Постоянные расходы на преобразование списков, вызов JIT-функции, запуск потокового runtime и создание процессов превышают пользу от нескольких операций. Этот случай показывает порог окупаемости: ускоренные подходы требуют достаточно большого массива.

## 9. Корректность и тесты

Запуск `python variant_4_optimized.py --test` завершился успешно: **3 теста, OK**.

- Полные выходы NumPy, Numba, `prange` с 1 и 4 потоками и ProcessPoolExecutor сравниваются с baseline на TINY, N=100 и N=200.
- Три последовательных запуска NumPy, Numba и prange дают одинаковый результат в пределах `rtol=1e-11`, `atol=1e-10`.
- Проверяется минимальный допустимый размер 3, тип `float64` и отклонение размера 2.
- ProcessPoolExecutor проверяется с Windows `spawn`, а результат собирается в исходном порядке.

Значения сумм квадратов являются вещественными. Для них использован допуск, потому что NumPy, Numba и разные порядки суммирования могут округлять последние разряды по-разному. В `prange` каждая итерация пишет отдельный элемент массива, поэтому гонок за результат нет. `fastmath=True` не использовался, что сохраняет более строгую численную семантику.

## 10. Выводы и правила выбора

Прогноз подтвердился на средних и крупных размерах. Чистый Python проигрывает из-за интерпретируемых вложенных циклов. NumPy даёт большой выигрыш за счёт операций в скомпилированном коде, но создаёт промежуточные оконные структуры. Numba на этой задаче оказался быстрее NumPy в core режиме, потому что компилирует прямые циклы без окон. `prange` даёт дополнительный выигрыш на N=1200, но проигрывает последовательному Numba на TINY.

NumPy удобен, когда данные уже представлены ndarray и операция естественно выражается через массивы. Numba подходит для сложных циклов, которые неудобно выразить векторными операциями, если можно заранее ограничить типы данных и принять cold-компиляцию. Чистый Python достаточен для маленьких входов и редких вызовов. Процессы оправданы при независимых крупных порциях, высокой стоимости одной порции и возможности переиспользовать долгоживущий пул. В текущем коде пул создаётся на каждый вызов, поэтому его накладные расходы особенно заметны.

Векторизация увеличивает память из-за окон и временных результатов. Numba требует совместимых типов и усложняет отладку. Версии Python, NumPy, Numba и LLVM должны быть совместимы. Результат зависит от числа ядер, настроек потоков, BLAS и фоновой нагрузки. `tracemalloc` не заменяет RSS для native allocations. Измерения быстрых функций требуют повторов и прогрева.

## 11. Воспроизведение

Из папки практики 7:

```powershell
python variant_4_optimized.py --test
python variant_4_optimized.py --model numpy
python benchmark.py
python graf.py
```

Для варианта без установленного Numba нужно установить совместимые версии NumPy и Numba. `benchmark_results.json` содержит все сырые измерения, а PNG-файлы построены из него. Исходный и оптимизированный код приведены ниже.

## 12. Приложение. Код

### Исходный файл variant_4.py

```python
"""
Вариант 4.
"""
import random
from typing import List

SIZES = [100, 200, 400, 800, 1200]
TINY = 4


def conv1d(signal: List[float], kernel: List[float]) -> List[float]:
    n, k = len(signal), len(kernel)
    out = []
    for i in range(n - k + 1):
        s = 0.0
        for j in range(k):
            s += signal[i + j] * kernel[j]
        out.append(s)
    return out


def conv2d(image: List[List[float]], kernel: List[List[float]]) -> List[List[float]]:
    h, w = len(image), len(image[0])
    kh, kw = len(kernel), len(kernel[0])
    out = []
    for i in range(h - kh + 1):
        row = []
        for j in range(w - kw + 1):
            s = 0.0
            for di in range(kh):
                for dj in range(kw):
                    s += image[i + di][j + dj] * kernel[di][dj]
            row.append(s)
        out.append(row)
    return out


def make_workload(size: int):
    rng = random.Random(17)
    signal = [rng.gauss(0, 1) for _ in range(size * 8)]
    kernel1 = [0.1, 0.2, 0.4, 0.2, 0.1]
    image = [[rng.random() for _ in range(size)] for _ in range(size)]
    kernel2 = [[1, 0, -1], [2, 0, -2], [1, 0, -1]]
    return signal, kernel1, image, kernel2


def run_baseline(workload):
    signal, k1, image, k2 = workload
    return conv1d(signal, k1), conv2d(image, k2)


def summarize(outputs):
    c1, c2 = outputs
    return sum(v * v for v in c1), sum(v * v for row in c2 for v in row)


def run_task(size: int):
    import time
    workload = make_workload(size)
    t0 = time.perf_counter()
    outputs = run_baseline(workload)
    elapsed = time.perf_counter() - t0
    return summarize(outputs), elapsed


if __name__ == "__main__":
    for s in SIZES:
        res, t = run_task(s)
        print(f"size={s:<6} {res}  time={t:.4f}s")

```

### Оптимизированный файл variant_4_optimized.py

```python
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

```
