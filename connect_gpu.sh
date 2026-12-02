#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

choose_python() {
  for cand in \
    "${PROJECT_DIR}/venv/bin/python" \
    "${PROJECT_DIR}/.venv/bin/python" \
    "$(command -v python3 || true)" \
    "$(command -v python || true)"
  do
    if [[ -n "$cand" && -x "$cand" ]]; then
      if "$cand" -c "import uvicorn, fastapi, torch" >/dev/null 2>&1; then
        echo "$cand"
        return 0
      fi
    fi
  done
  return 1
}

PYTHON_BIN="$(choose_python || true)"
if [[ -z "$PYTHON_BIN" ]]; then
  echo "Ошибка: не найден Python с установленными uvicorn, fastapi и torch."
  echo "Если venv уже есть, восстановите PyTorch и веб-зависимости:"
  echo "  source venv/bin/activate && pip install --force-reinstall torch && pip install -e \".[web]\""
  exit 1
fi

cd "$PROJECT_DIR"
exec "$PYTHON_BIN" -m web.connect_gpu "$@"
