# gpu-kernel

Учебный репозиторий: бейзлайн в PyTorch → потом Triton/CUDA.

## Что уже есть

- **RMSNorm** в чистом PyTorch (`rms_norm_naive`) — эталон для сравнения с фьюженным кернелом.
- Тесты корректности (на CPU или CUDA).

## Установка

```bash
cd gpu-kernel
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Нужен PyTorch с CUDA — ставь с [pytorch.org](https://pytorch.org/) под свою систему.

## Тесты

```bash
pytest -q
```

## Бенч бейзлайна

```bash
python benchmarks/bench_baseline.py --batch 8 --seq 512 --hidden 768
```

## Структура

- `src/gpu_kernel/baseline.py` — наивная реализация RMSNorm.
- `tests/` — проверка совпадения с fp32-референсом и с `F.rms_norm` (если есть).
- `benchmarks/` — замеры latency.

Дальше: добавить `triton_impl.py` с одним кернелом и сравнить в том же бенче.
