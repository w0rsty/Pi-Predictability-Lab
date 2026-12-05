# Веб-лаборатория `Pi-Predictability-Lab`

Гибридный интерфейс исследования: автономная статическая витрина для GitHub Pages / Vercel + локальный мост **BYO-Compute (Bring Your Own GPU)** на FastAPI.

## Архитектура

- `web/export_static_data.py` — собирает канонический `web/frontend/public/data/lab_data.json` напрямую из `results/01..07/*.csv`, `*.json` и реальных фрагментов из `data/`, а также вызывает `export_arena_data.py` и `export_dream_seeds.py`.
- `web/export_onnx_models.py` — экспортирует 4 модели `DigitTransformer` (`true_pi`, `csprng_backdoor`, `champernowne`, `e_cf`) в формат ONNX (opset 17) для автономного инференса в браузере через `onnxruntime-web` (WASM SIMD).
- `web/frontend/` — клиент на Vite + React 19 + TypeScript + Tailwind CSS v4 + Plotly.js + KaTeX + `onnxruntime-web` (через выделенный Web Worker) + браузерный `PPM-C (o≤6)` + Аудиостенд (Web Audio API) + Canvas 2D Random Walk.
- `web/server.py` и `web/services/` — асинхронный локальный мост на `127.0.0.1:8000` (AST-парсер `mpmath` без `eval()`, `PPM-C`, живой инференс PyTorch, экспресс-обучение детектора закладок, автогенерация (Rollout) и многоголовая абляция на чекпойнтах из `runs/`).

## 1. Единый локальный запуск (витрина + GPU-мост)

Установите веб-зависимости и соберите статику один раз:

```bash
pip install -e ".[web]"
cd web/frontend && npm ci && npm run build && cd ../..
uvicorn web.server:app --host 127.0.0.1 --port 8000
```

Откройте `http://127.0.0.1:8000` — мост подключится автоматически.

## 2. Режим разработки (Vite HMR + FastAPI)

В двух терминалах из корня репозитория:

```bash
uvicorn web.server:app --host 127.0.0.1 --port 8000 --reload
```

```bash
cd web/frontend && npm run dev
```

## 3. Обновление данных и ONNX-весов витрины

После новых прогонов пересоберите JSON-артефакты (`lab_data.json`, `arena_rounds.json`, `dream_seeds.json`) и ONNX-модели:

```bash
python web/export_static_data.py
python web/export_onnx_models.py
```

## 4. Подключение своей видеокарты к публичному сайту (в 1 клик)

Для запуска на вашем ПК или у любого другого пользователя подготовлен кроссплатформенный скрипт `connect_gpu` ([`web/connect_gpu.py`](connect_gpu.py), обёртки [`connect_gpu.sh`](../connect_gpu.sh) для Linux/macOS и [`connect_gpu.bat`](../connect_gpu.bat) для Windows):

- **На том же ПК (без туннелей и ограничений трафика):**
  ```bash
  ./connect_gpu.sh --local --open
  ```
- **Для доступа с другого компьютера (через бесплатные туннели без платной подписки):**
  ```bash
  ./connect_gpu.sh --open          # Linux / macOS
  connect_gpu.bat --open           # Windows
  ```
  Оркестратор сам поднимает `uvicorn`, генерирует `LAB_API_TOKEN`, выбирает доступный провайдер (`tailscale` -> `tuna` -> `cloudflared` -> `ngrok` -> `ssh localhost.run`), проверяет реальный CORS `OPTIONS` + JSON `/api/health` и открывает Magic Link вида `https://.../#gpu=<URL>&token=<TOKEN>` (токен хранится во фрагменте `#`, очищается из адресной строки и сохраняется только в `sessionStorage`). При обрыве бесплатной сессии встроенный watchdog переподнимает туннель без перезагрузки весов в GPU.
- **Фоновый автозапуск при старте ОС (`systemd --user` / `LaunchAgent` / Windows `Startup`):**
  ```bash
  ./connect_gpu.sh --install-autostart   # установка и постоянный токен в bridge.env
  ./connect_gpu.sh --status              # актуальный URL туннеля и 1-клик ссылка
  ./connect_gpu.sh --uninstall-autostart # удаление службы
  ```
