# FastAPI BYO-GPU Local Bridge (127.0.0.1:8000) + опциональная раздача статической сборки dist/
import asyncio
import inspect
import json
import os
import re
import secrets
import threading
import time
from contextlib import asynccontextmanager
from typing import Any, Literal

import numpy as np
import torch
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from web.services.arena_service import generate_live_arena_session
from web.services.backdoor_trainer import train_custom_backdoor_sync
from web.services.mech_interp_service import run_multi_head_ablation_sync, run_xray_inspection_sync
from web.services.model_registry import ROOT_DIR, ModelRegistry
from web.services.safe_math import SafeMathError
from web.services.sandbox_service import (
    analyze_cpu_part_sync,
    build_verdict,
    eval_loaded_models_sync,
    generate_dream_sync,
    generate_sequence_sync,
)

STATIC_DATA_PATH = ROOT_DIR / "web" / "frontend" / "public" / "data" / "lab_data.json"
DIST_DIR = ROOT_DIR / "web" / "frontend" / "dist"
LAB_API_TOKEN = os.getenv("LAB_API_TOKEN", "").strip()
_LOCAL_ORIGIN_RE = re.compile(r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$")
_STATIC_CACHE: dict[str, Any] = {"sig": None, "data": None}


def _get_lab_token() -> str:
    env_val = os.getenv("LAB_API_TOKEN")
    if env_val is not None:
        return env_val.strip()
    return LAB_API_TOKEN.strip()


def verify_lab_token(
    request: Request,
    x_lab_token: str | None = Header(default=None, alias="X-Lab-Token"),
) -> None:
    """Проверяет X-Lab-Token и блокирует удалённый кросс-доменный POST в открытом режиме."""
    expected = _get_lab_token()
    if not expected:
        if request.method.upper() == "POST":
            origin = (request.headers.get("origin") or "").strip()
            host = (request.headers.get("host") or "").strip()
            same_origin = bool(host) and origin == f"{request.url.scheme}://{host}"
            if origin and not same_origin and not _LOCAL_ORIGIN_RE.match(origin):
                raise HTTPException(
                    status_code=401,
                    detail="Удалённый кросс-доменный POST требует задания LAB_API_TOKEN",
                )
        return
    if not x_lab_token or not secrets.compare_digest(x_lab_token.strip(), expected):
        raise HTTPException(
            status_code=401,
            detail="Требуется корректный токен доступа (X-Lab-Token)",
        )


async def _run_gpu_serialized(
    registry: ModelRegistry,
    timeout_s: float,
    timeout_msg: str,
    fn: Any,
    *args: Any,
    cancel_event: threading.Event | None = None,
) -> Any:
    try:
        await asyncio.wait_for(registry.gpu_semaphore.acquire(), timeout=timeout_s)
    except TimeoutError as exc:
        raise HTTPException(
            status_code=503,
            detail="GPU-мост занят другим расчётом, повторите через пару секунд",
        ) from exc

    def _run_locked() -> Any:
        with registry.gpu_thread_lock:
            return fn(*args)

    try:
        return await asyncio.wait_for(asyncio.to_thread(_run_locked), timeout=timeout_s)
    except TimeoutError as exc:
        if cancel_event is not None:
            cancel_event.set()
        raise HTTPException(status_code=408, detail=timeout_msg) from exc
    except torch.cuda.OutOfMemoryError as exc:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise HTTPException(
            status_code=503,
            detail="Недостаточно видеопамяти GPU (CUDA OOM); уменьшите размер запроса",
        ) from exc
    finally:
        registry.gpu_semaphore.release()


class GenerateRequest(BaseModel):
    mode: Literal["formula", "rational", "backdoor"]
    expression: str | None = Field(default=None, max_length=160)
    numerator: int = Field(default=1, ge=0, le=1_000_000)
    denominator: int = Field(default=97, ge=1, le=500_000)
    length: int = Field(default=2500, ge=100, le=50_000)
    radix: int = Field(default=10, ge=2, le=256)


class AnalyzeRequest(BaseModel):
    name: str = Field(default="custom_sequence", max_length=80)
    digits: list[int] = Field(..., min_length=100, max_length=50_000)
    mask: list[int] | None = Field(default=None, max_length=50_000)
    radix: int = Field(default=10, ge=2, le=256)
    run_ppm: bool = True
    run_models: bool = True


class AblateRequest(BaseModel):
    dataset: Literal["true_pi", "e_cf", "champernowne", "rational_1_97", "csprng_backdoor"]
    ablate_heads: list[tuple[int, int]] = Field(default_factory=list, max_length=12)
    max_windows: int = Field(default=4000, ge=64, le=4000)


class XRayRequest(BaseModel):
    dataset: Literal[
        "true_pi",
        "e_cf",
        "champernowne",
        "rational_1_97",
        "rational_1_999983",
        "csprng_backdoor",
    ]
    sample_idx: int | None = Field(default=None, ge=0, le=500_000)
    find_next_trigger: bool = False
    traj_steps: int = Field(default=80, ge=16, le=128)
    focus_layer: int | None = Field(default=None, ge=0, le=4)
    focus_head: int | None = Field(default=None, ge=0, le=5)


class ArenaSessionRequest(BaseModel):
    dataset: Literal["true_pi", "csprng_backdoor", "champernowne", "e_cf", "rational_1_97", "blind_audit"]
    n_rounds: int = Field(default=15, ge=5, le=25)
    seed: int | None = Field(default=None, ge=0, le=2_147_483_647)


class TrainBackdoorRequest(BaseModel):
    lag_a: int = Field(default=31, ge=2, le=48)
    lag_b: int = Field(default=11, ge=2, le=48)
    prev_threshold: int = Field(default=4, ge=1, le=9)
    coeff_a: int = Field(default=4, ge=0, le=9)
    coeff_b: int = Field(default=1, ge=0, le=9)
    coeff_const: int = Field(default=5, ge=0, le=9)
    length: int = Field(default=32_000, ge=2000, le=60_000)
    epochs: int | None = Field(default=None, ge=2, le=30)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)


class DreamRequest(BaseModel):
    dataset: Literal["true_pi", "champernowne", "e_cf", "csprng_backdoor"]
    seed_tokens: list[int] = Field(..., min_length=64, max_length=64)
    steps: int = Field(default=300, ge=10, le=1000)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_k: int = Field(default=0, ge=0, le=10)
    random_seed: int = Field(default=42, ge=0, le=2_147_483_647)


@asynccontextmanager
async def lifespan(app: FastAPI):
    registry = ModelRegistry(ROOT_DIR)
    await asyncio.to_thread(registry.load_all)
    app.state.registry = registry
    try:
        yield
    finally:
        registry.clear()


app = FastAPI(
    title="Pi-Predictability-Lab BYO-GPU Bridge",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS для локального Vite, GitHub Pages (включая форки массовых пользователей) и HTTPS-туннелей
_extra_cors_regex = os.getenv("PI_LAB_CORS_ORIGIN_REGEX", "").strip()
_base_cors_regex = (
    r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$|"
    r"^https://[a-zA-Z0-9-]+\.github\.io$"
)
_cors_kwargs = {
    "allow_origins": ["https://w0rsty.github.io"],
    "allow_origin_regex": f"{_base_cors_regex}|{_extra_cors_regex}" if _extra_cors_regex else _base_cors_regex,
    "allow_credentials": False,
    "allow_methods": ["GET", "POST", "OPTIONS"],
    "allow_headers": [
        "Content-Type",
        "X-Lab-Token",
        "tuna-skip-browser-warning",
        "ngrok-skip-browser-warning",
        "bypass-tunnel-reminder",
        "Accept",
        "Origin",
    ],
}
if "allow_private_network" in inspect.signature(CORSMiddleware.__init__).parameters:
    _cors_kwargs["allow_private_network"] = True
app.add_middleware(CORSMiddleware, **_cors_kwargs)


@app.middleware("http")
async def add_private_network_access_header(request: Request, call_next):
    response = await call_next(request)
    # PNA-заголовок выдаём только при подтверждённом CORS-origin браузера
    if (
        "access-control-allow-origin" in response.headers
        and (request.method == "OPTIONS" or request.headers.get("access-control-request-private-network") == "true")
    ):
        response.headers["Access-Control-Allow-Private-Network"] = "true"
    return response


@app.get("/api/health")
async def api_health(
    request: Request,
    x_lab_token: str | None = Header(default=None, alias="X-Lab-Token"),
):
    registry: ModelRegistry = request.app.state.registry
    payload = registry.health_payload()
    expected = _get_lab_token()
    payload["auth_required"] = bool(expected)
    payload["auth_valid"] = (not expected) or bool(
        x_lab_token and secrets.compare_digest(x_lab_token.strip(), expected)
    )
    return payload


def _read_cached_static_data() -> Any:
    st = STATIC_DATA_PATH.stat()
    sig = (st.st_mtime_ns, st.st_size)
    if _STATIC_CACHE["sig"] == sig and _STATIC_CACHE["data"] is not None:
        return _STATIC_CACHE["data"]
    parsed = json.loads(STATIC_DATA_PATH.read_text(encoding="utf-8"))
    _STATIC_CACHE["sig"] = sig
    _STATIC_CACHE["data"] = parsed
    return parsed


@app.get("/api/static-data")
async def api_static_data():
    if not STATIC_DATA_PATH.exists():
        raise HTTPException(status_code=404, detail="lab_data.json ещё не собран; запустите web/export_static_data.py")
    data = await asyncio.to_thread(_read_cached_static_data)
    return JSONResponse(content=data)


@app.post("/api/sandbox/generate")
async def api_sandbox_generate(req: GenerateRequest, _: None = Depends(verify_lab_token)):
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(
                generate_sequence_sync,
                req.mode,
                req.length,
                req.radix,
                req.expression,
                req.numerator,
                req.denominator,
            ),
            timeout=25.0,
        )
    except (SafeMathError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except TimeoutError as exc:
        raise HTTPException(status_code=408, detail="Превышен таймаут вычисления (25с)") from exc


@app.post("/api/sandbox/analyze")
async def api_sandbox_analyze(req: AnalyzeRequest, request: Request, _: None = Depends(verify_lab_token)):
    t0 = time.perf_counter()
    if req.mask is not None and len(req.mask) != len(req.digits):
        raise HTTPException(status_code=400, detail="Длина mask должна совпадать с длиной digits")
    digits = np.asarray(req.digits, dtype=np.int64)
    if np.any(digits < 0) or np.any(digits >= req.radix):
        raise HTTPException(status_code=400, detail=f"Все цифры должны быть в [0, {req.radix - 1}]")
    digits_u8 = digits.astype(np.uint8)
    mask_u8 = None
    if req.mask is not None:
        mask_arr = np.asarray(req.mask, dtype=np.int64)
        if np.any((mask_arr != 0) & (mask_arr != 1)):
            raise HTTPException(status_code=422, detail="Все значения mask должны быть 0 или 1")
        mask_u8 = mask_arr.astype(np.uint8)

    try:
        cpu_out = await asyncio.wait_for(
            asyncio.to_thread(analyze_cpu_part_sync, req.name, digits_u8, req.radix, req.run_ppm),
            timeout=25.0,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except TimeoutError as exc:
        raise HTTPException(status_code=408, detail="Превышен таймаут статистического анализа (25с)") from exc

    registry: ModelRegistry = request.app.state.registry
    neural_out: list[dict] = []
    if req.run_models:
        neural_out = await _run_gpu_serialized(
            registry,
            25.0,
            "Превышен таймаут нейросетевого анализа на GPU (25с)",
            eval_loaded_models_sync,
            registry,
            digits_u8,
            mask_u8,
            req.radix,
        )

    verdict = build_verdict(req.radix, cpu_out["stats"], cpu_out["ppm"], neural_out)
    return {
        "name": req.name,
        "radix": req.radix,
        "length": int(len(digits_u8)),
        "stats": cpu_out["stats"],
        "ppm": cpu_out["ppm"],
        "neural_models": neural_out,
        "verdict": verdict,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


@app.post("/api/mech-interp/ablate")
async def api_mech_interp_ablate(req: AblateRequest, request: Request, _: None = Depends(verify_lab_token)):
    for l_idx, h_idx in req.ablate_heads:
        if not (0 <= l_idx < 3 and 0 <= h_idx < 4):
            raise HTTPException(status_code=400, detail="Индексы голов должны быть в пределах layer=[0..2], head=[0..3]")
    registry: ModelRegistry = request.app.state.registry
    try:
        return await _run_gpu_serialized(
            registry,
            25.0,
            "Превышен таймаут GPU-абляции (25с)",
            run_multi_head_ablation_sync,
            registry,
            req.dataset,
            req.ablate_heads,
            req.max_windows,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/mech-interp/xray")
async def api_mech_interp_xray(req: XRayRequest, request: Request, _: None = Depends(verify_lab_token)):
    registry: ModelRegistry = request.app.state.registry
    try:
        return await _run_gpu_serialized(
            registry,
            20.0,
            "Превышен таймаут X-Ray анализа на GPU (20с)",
            run_xray_inspection_sync,
            registry,
            req.dataset,
            req.sample_idx,
            req.find_next_trigger,
            req.traj_steps,
            req.focus_layer,
            req.focus_head,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/arena/session")
async def api_arena_session(req: ArenaSessionRequest, request: Request, _: None = Depends(verify_lab_token)):
    registry: ModelRegistry = request.app.state.registry
    try:
        return await _run_gpu_serialized(
            registry,
            30.0,
            "Превышен таймаут генерации сессии Арены (30с)",
            generate_live_arena_session,
            registry,
            req.dataset,
            req.n_rounds,
            req.seed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/sandbox/train-backdoor")
async def api_sandbox_train_backdoor(
    req: TrainBackdoorRequest,
    request: Request,
    _: None = Depends(verify_lab_token),
):
    if req.lag_a == req.lag_b:
        raise HTTPException(status_code=400, detail="Лаги lag_a и lag_b должны различаться")
    registry: ModelRegistry = request.app.state.registry
    cancel_event = threading.Event()
    try:
        return await _run_gpu_serialized(
            registry,
            45.0,
            "Превышен таймаут экспресс-обучения детектора (45с)",
            train_custom_backdoor_sync,
            registry.device,
            req.lag_a,
            req.lag_b,
            req.prev_threshold,
            req.coeff_a,
            req.coeff_b,
            req.coeff_const,
            req.length,
            req.epochs,
            req.seed,
            cancel_event,
            cancel_event=cancel_event,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/sandbox/dream")
async def api_sandbox_dream(
    req: DreamRequest,
    request: Request,
    _: None = Depends(verify_lab_token),
):
    registry: ModelRegistry = request.app.state.registry
    try:
        return await _run_gpu_serialized(
            registry,
            30.0,
            "Превышен таймаут авторегрессионной генерации (30с)",
            generate_dream_sync,
            registry,
            req.dataset,
            req.seed_tokens,
            req.steps,
            req.temperature,
            req.top_k,
            req.random_seed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# Монтируем статическую сборку Vite последней, чтобы не перехватывать /api/*
if DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=str(DIST_DIR), html=True), name="frontend")
