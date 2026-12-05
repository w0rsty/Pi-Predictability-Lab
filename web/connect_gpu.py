# Кроссплатформенный оркестратор BYO-GPU моста: авто-туннели без подписки, watchdog и автозапуск
import argparse
import json
import os
import platform
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_SITE_URL = "https://w0rsty.github.io/Pi-Predictability-Lab/"
SYSTEMD_UNIT_NAME = "pi-lab-gpu.service"
MAC_PLIST_LABEL = "io.github.w0rsty.pi-lab-gpu"
ANSI_RE = re.compile(r"\x1B\[[0-9;]*[A-Za-z]")


@dataclass
class TunnelSession:
    provider: str
    public_url: str
    process: subprocess.Popen[str] | None
    extra: dict[str, Any]


def get_config_dir() -> Path:
    custom = os.getenv("PI_LAB_CONFIG_DIR", "").strip()
    if custom:
        return Path(custom).expanduser()
    if sys.platform == "win32":
        base = Path(os.getenv("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        return base / "PiPredictabilityLab"
    return Path(os.getenv("XDG_CONFIG_HOME") or (Path.home() / ".config")) / "pi-predictability-lab"


def load_env_file(env_path: Path) -> dict[str, str]:
    data: dict[str, str] = {}
    if not env_path.exists():
        return data
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        data[key.strip()] = val.strip().strip('"').strip("'")
    return data


def _write_secure_atomic(target_path: Path, tmp_path: Path, content: str) -> None:
    if sys.platform != "win32":
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            fp.write(content)
        os.replace(tmp_path, target_path)
        os.chmod(target_path, 0o600)
    else:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, target_path)


def save_env_file(env_path: Path, values: dict[str, str]) -> None:
    env_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Локальная конфигурация GPU-моста Pi-Predictability-Lab (не коммитьте токены)"]
    for key, val in values.items():
        if val != "":
            lines.append(f'{key}="{val}"')
    tmp = env_path.with_suffix(".env.tmp")
    _write_secure_atomic(env_path, tmp, "\n".join(lines) + "\n")


def write_status_file(status_path: Path, payload: dict[str, Any]) -> None:
    status_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = status_path.with_suffix(".json.tmp")
    _write_secure_atomic(status_path, tmp, json.dumps(payload, ensure_ascii=False, indent=2))


def build_magic_link(site_url: str, gpu_url: str, token: str | None) -> str:
    # Фрагмент #gpu=...&token=... не отправляется на сервер GitHub в HTTP-запросах
    clean_site = site_url.strip() or DEFAULT_SITE_URL
    if not clean_site.endswith("/") and "#" not in clean_site:
        clean_site += "/"
    clean_site = clean_site.split("#", 1)[0]
    params = [("gpu", gpu_url.rstrip("/"))]
    if token:
        params.append(("token", token))
    return f"{clean_site}#{urllib.parse.urlencode(params)}"


def resolve_token(cli_token: str | None, persist: bool, no_auth: bool, config_dir: Path) -> str:
    if no_auth:
        return ""
    env_path = config_dir / "bridge.env"
    stored = load_env_file(env_path)
    if cli_token and cli_token.strip():
        tok = cli_token.strip()
        if persist:
            stored["LAB_API_TOKEN"] = tok
            save_env_file(env_path, stored)
        return tok
    env_tok = os.getenv("LAB_API_TOKEN", "").strip()
    if env_tok:
        return env_tok
    if stored.get("LAB_API_TOKEN"):
        return stored["LAB_API_TOKEN"]
    tok = f"pi-{secrets.token_urlsafe(24)}"
    if persist:
        stored["LAB_API_TOKEN"] = tok
        save_env_file(env_path, stored)
    return tok


def extract_tunnel_url(provider: str, text: str) -> str | None:
    clean = ANSI_RE.sub("", text)
    if provider == "tuna":
        m = re.search(r"Forwarding\s+(https://[a-zA-Z0-9._-]+)", clean)
        return m.group(1) if m else None
    if provider == "cloudflared":
        m = re.search(r"(https://[a-zA-Z0-9-]+\.trycloudflare\.com)", clean)
        return m.group(1) if m else None
    if provider == "ssh":
        m = re.search(r"(https://[a-zA-Z0-9.-]+\.(?:lhr\.life|lhrtunnel\.link))", clean)
        return m.group(1) if m else None
    if provider == "ngrok":
        m = re.search(r"(https://[a-zA-Z0-9.-]+\.ngrok(?:-free)?\.(?:app|io|dev))", clean)
        return m.group(1) if m else None
    return None


BROWSER_UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"


def probe_http_health(
    base_url: str,
    token: str = "",
    site_origin: str = "https://w0rsty.github.io",
    check_cors_preflight: bool = True,
    timeout: float = 4.0,
) -> tuple[bool, dict[str, Any] | None, str]:
    url = f"{base_url.rstrip('/')}/api/health"
    headers = {
        "User-Agent": BROWSER_UA if check_cors_preflight else "pi-lab-health/1.0",
        "Origin": site_origin,
        "tuna-skip-browser-warning": "true",
        "ngrok-skip-browser-warning": "true",
    }
    if token:
        headers["X-Lab-Token"] = token
    try:
        if check_cors_preflight:
            opt_req = urllib.request.Request(
                url,
                method="OPTIONS",
                headers={
                    "User-Agent": BROWSER_UA,
                    "Origin": site_origin,
                    "Access-Control-Request-Method": "GET",
                    "Access-Control-Request-Headers": "x-lab-token, tuna-skip-browser-warning",
                },
            )
            with urllib.request.urlopen(opt_req, timeout=timeout) as opt_res:
                if opt_res.status not in (200, 204):
                    return False, None, f"CORS OPTIONS статус {opt_res.status}"
                acao = (opt_res.headers.get("Access-Control-Allow-Origin") or "").strip()
                if acao not in (site_origin, "*"):
                    return False, None, f"Прокси перехватил CORS OPTIONS (Access-Control-Allow-Origin={acao or 'нет'})"
        get_req = urllib.request.Request(url, method="GET", headers=headers)
        with urllib.request.urlopen(get_req, timeout=timeout) as res:
            ct = (res.headers.get("Content-Type") or "").lower()
            if "application/json" not in ct:
                return False, None, f"Получен {ct or 'неизвестный тип'} вместо JSON (прокси-заглушка)"
            payload = json.loads(res.read().decode("utf-8"))
            if payload.get("status") != "ok":
                return False, payload, "Ответ /api/health не содержит status=ok"
            if payload.get("auth_required") and not payload.get("auth_valid"):
                return False, payload, "Токен отклонён сервером (auth_valid=false)"
            return True, payload, ""
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        return False, None, str(exc)


def _is_port_busy(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.4)
        return s.connect_ex((host, port)) == 0


def start_uvicorn(port: int, token: str, log_dir: Path) -> tuple[subprocess.Popen[str] | None, bool, Path]:
    local_url = f"http://127.0.0.1:{port}"
    log_path = log_dir / "uvicorn.log"
    if _is_port_busy("127.0.0.1", port):
        ok, payload, err = probe_http_health(local_url, token=token, check_cors_preflight=False, timeout=2.5)
        if ok:
            return None, True, log_path
        detail = err or ("нужен совпадающий токен" if payload else "порт занят другим процессом")
        raise RuntimeError(f"Порт {port} уже занят ({detail}). Задайте --port {port + 1} или передайте действующий токен.")

    env = os.environ.copy()
    env["LAB_API_TOKEN"] = token
    env.setdefault("PYTHONUNBUFFERED", "1")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_fp = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "web.server:app", "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=str(ROOT_DIR),
        env=env,
        stdout=log_fp,
        stderr=subprocess.STDOUT,
        text=True,
    )
    log_fp.close()
    for _ in range(90):
        if proc.poll() is not None:
            log_fp.close()
            tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-15:])
            raise RuntimeError(f"FastAPI завершился при старте (код {proc.returncode}):\n{tail}")
        ok, _, _ = probe_http_health(local_url, token=token, check_cors_preflight=False, timeout=1.5)
        if ok:
            return proc, False, log_path
        time.sleep(0.5)
    proc.terminate()
    raise RuntimeError(f"FastAPI не ответил на {local_url}/api/health за 45 секунд. Лог: {log_path}")


def _wait_process_url_and_verify(
    provider: str,
    cmd: list[str],
    token: str,
    site_origin: str,
    log_path: Path,
    startup_timeout: float = 16.0,
    verify_attempts: int = 8,
) -> tuple[TunnelSession | None, str]:
    # Пишем вывод туннеля прямо в файл, чтобы PIPE-буфер ОС не заблокировал долгую сессию
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fp = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_fp, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True)
    log_fp.close()
    public_url: str | None = None
    deadline = time.monotonic() + startup_timeout
    try:
        while time.monotonic() < deadline:
            text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
            url = extract_tunnel_url(provider, text)
            if url:
                public_url = url
                break
            if provider == "ngrok":
                public_url = _query_ngrok_local_api()
                if public_url:
                    break
            if proc.poll() is not None:
                break
            time.sleep(0.25)

        if not public_url:
            raw = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
            lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
            _terminate_proc(proc)
            tail = " | ".join(lines[-4:]) if lines else f"код выхода {proc.poll()}"
            return None, f"{provider}: не получен публичный URL ({tail})"

        last_err = ""
        for _ in range(verify_attempts):
            if proc.poll() is not None:
                break
            ok, _, err = probe_http_health(public_url, token=token, site_origin=site_origin, check_cors_preflight=True, timeout=4.0)
            if ok:
                return TunnelSession(provider=provider, public_url=public_url, process=proc, extra={"log_path": str(log_path)}), ""
            last_err = err
            time.sleep(1.2)
        _terminate_proc(proc)
        return None, f"{provider} ({public_url}): проверка доступности не прошла — {last_err}"
    except Exception as exc:
        _terminate_proc(proc)
        return None, f"{provider}: {exc}"


def _query_ngrok_local_api() -> str | None:
    try:
        with urllib.request.urlopen("http://127.0.0.1:4040/api/tunnels", timeout=1.5) as res:
            data = json.loads(res.read().decode("utf-8"))
        for item in data.get("tunnels", []):
            pub = item.get("public_url", "")
            if pub.startswith("https://"):
                return pub
    except Exception:
        return None
    return None


def _try_tuna(port: int, token: str, site_origin: str, subdomain: str, log_dir: Path) -> tuple[TunnelSession | None, str]:
    if not shutil.which("tuna"):
        return None, "tuna не установлен"
    attempts: list[list[str]] = []
    if subdomain:
        attempts.append(["tuna", "http", str(port), "--no-colors", f"--subdomain={subdomain}"])
    # Не передаём --cors в tuna, чтобы прокси не дублировал Access-Control-Allow-Origin поверх FastAPI
    attempts.append(["tuna", "http", str(port), "--no-colors"])
    errors: list[str] = []
    for idx, cmd in enumerate(attempts):
        sess, err = _wait_process_url_and_verify("tuna", cmd, token, site_origin, log_dir / f"tuna_{idx}.log", startup_timeout=15.0)
        if sess is not None:
            return sess, ""
        errors.append(err)
    return None, " ; ".join(errors)


def _try_cloudflared(port: int, token: str, site_origin: str, cf_token: str, log_dir: Path) -> tuple[TunnelSession | None, str]:
    if not shutil.which("cloudflared"):
        return None, "cloudflared не установлен"
    if cf_token:
        proc = subprocess.Popen(
            ["cloudflared", "tunnel", "--no-autoupdate", "run", "--token", cf_token],
            stdout=(log_dir / "cloudflared_named.log").open("w", encoding="utf-8"),
            stderr=subprocess.STDOUT,
            text=True,
        )
        time.sleep(3.0)
        cf_url = os.getenv("CLOUDFLARE_PUBLIC_URL", "").strip()
        if cf_url:
            ok, _, err = probe_http_health(cf_url, token=token, site_origin=site_origin, check_cors_preflight=True)
            if ok:
                return TunnelSession(provider="cloudflared-named", public_url=cf_url, process=proc, extra={}), ""
            _terminate_proc(proc)
            return None, f"cloudflared-named ({cf_url}): {err}"
        _terminate_proc(proc)
        return None, "Для CLOUDFLARE_TUNNEL_TOKEN задайте также CLOUDFLARE_PUBLIC_URL"

    errors: list[str] = []
    for proto_args, tag in (([], "quic"), (["--protocol", "http2"], "http2")):
        cmd = ["cloudflared", "tunnel", "--no-autoupdate", *proto_args, "--url", f"http://127.0.0.1:{port}"]
        sess, err = _wait_process_url_and_verify("cloudflared", cmd, token, site_origin, log_dir / f"cloudflared_{tag}.log", startup_timeout=14.0, verify_attempts=7)
        if sess is not None:
            return sess, ""
        errors.append(err)
    return None, " ; ".join(errors)


def _try_tailscale(port: int, token: str, site_origin: str) -> tuple[TunnelSession | None, str]:
    if not shutil.which("tailscale"):
        return None, "tailscale не установлен"
    try:
        st = subprocess.run(["tailscale", "status", "--json"], capture_output=True, text=True, timeout=4.0)
        if st.returncode != 0:
            return None, "tailscale не активен"
        info = json.loads(st.stdout)
        if info.get("BackendState") != "Running":
            return None, f"tailscale состояние: {info.get('BackendState')}"
        dns_name = (info.get("Self", {}).get("DNSName") or "").rstrip(".")
        if not dns_name:
            return None, "tailscale не вернул DNSName"
        fun = subprocess.run(["tailscale", "funnel", "--bg", str(port)], capture_output=True, text=True, timeout=10.0)
        if fun.returncode != 0:
            return None, f"tailscale funnel недоступен: {fun.stderr.strip() or fun.stdout.strip()}"
        pub = f"https://{dns_name}"
        ok, _, err = probe_http_health(pub, token=token, site_origin=site_origin, check_cors_preflight=True, timeout=5.0)
        if ok:
            return TunnelSession(provider="tailscale", public_url=pub, process=None, extra={"funnel_bg": True}), ""
        subprocess.run(["tailscale", "funnel", "--bg", "off"], capture_output=True, text=True, timeout=5.0)
        return None, f"tailscale ({pub}): {err}"
    except Exception as exc:
        return None, f"tailscale: {exc}"


def _try_ngrok(port: int, token: str, site_origin: str, log_dir: Path) -> tuple[TunnelSession | None, str]:
    if not shutil.which("ngrok"):
        return None, "ngrok не установлен"
    cmd = ["ngrok", "http", str(port), "--log=stdout"]
    return _wait_process_url_and_verify("ngrok", cmd, token, site_origin, log_dir / "ngrok.log", startup_timeout=14.0, verify_attempts=6)


def _try_ssh(port: int, token: str, site_origin: str, log_dir: Path) -> tuple[TunnelSession | None, str]:
    if not shutil.which("ssh"):
        return None, "ssh не установлен"
    cmd = [
        "ssh", "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=10",
        "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3",
        "-o", "ExitOnForwardFailure=yes", "-R", f"80:127.0.0.1:{port}", "nokey@localhost.run",
    ]
    return _wait_process_url_and_verify("ssh", cmd, token, site_origin, log_dir / "ssh_lhr.log", startup_timeout=15.0, verify_attempts=6)


def open_best_tunnel(
    provider: str,
    port: int,
    token: str,
    site_origin: str,
    tuna_subdomain: str,
    cf_token: str,
    log_dir: Path,
) -> tuple[TunnelSession | None, list[str]]:
    if provider == "local":
        return None, []
    order = (
        ["tailscale", "ssh", "cloudflared", "tuna", "ngrok"]
        if provider == "auto"
        else [provider]
    )
    if provider == "auto" and tuna_subdomain and "tuna" in order:
        order = ["tuna", "tailscale", "cloudflared", "ngrok", "ssh"]
    notes: list[str] = []
    for name in order:
        if name == "tailscale":
            sess, err = _try_tailscale(port, token, site_origin)
        elif name == "tuna":
            sess, err = _try_tuna(port, token, site_origin, tuna_subdomain, log_dir)
        elif name == "cloudflared":
            sess, err = _try_cloudflared(port, token, site_origin, cf_token, log_dir)
        elif name == "ngrok":
            sess, err = _try_ngrok(port, token, site_origin, log_dir)
        elif name == "ssh":
            sess, err = _try_ssh(port, token, site_origin, log_dir)
        else:
            sess, err = None, f"Неизвестный провайдер: {name}"
        if sess is not None:
            return sess, notes
        if err:
            notes.append(err)
    return None, notes


def _terminate_proc(proc: subprocess.Popen[str] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()


def close_tunnel_session(sess: TunnelSession | None) -> None:
    if sess is None:
        return
    _terminate_proc(sess.process)
    if sess.provider == "tailscale" and sess.extra.get("funnel_bg") and shutil.which("tailscale"):
        subprocess.run(["tailscale", "funnel", "reset"], capture_output=True, text=True, timeout=5.0)


def render_systemd_unit(python_exe: Path, port: int, provider: str) -> str:
    args = f"-m web.connect_gpu --daemon --persist-token --port {port} --provider {provider}"
    return (
        "[Unit]\n"
        "Description=Pi-Predictability-Lab BYO-GPU Bridge\n"
        "After=network-online.target\n"
        "Wants=network-online.target\n\n"
        "[Service]\n"
        "Type=simple\n"
        f"WorkingDirectory={ROOT_DIR}\n"
        f'ExecStart="{python_exe}" {args}\n'
        "Restart=always\n"
        "RestartSec=5\n"
        "Environment=PYTHONUNBUFFERED=1\n\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )


def render_macos_plist(python_exe: Path, port: int, provider: str, log_dir: Path) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
        '<plist version="1.0"><dict>\n'
        f"  <key>Label</key><string>{MAC_PLIST_LABEL}</string>\n"
        f"  <key>WorkingDirectory</key><string>{ROOT_DIR}</string>\n"
        "  <key>ProgramArguments</key><array>\n"
        f"    <string>{python_exe}</string><string>-m</string><string>web.connect_gpu</string>\n"
        f"    <string>--daemon</string><string>--persist-token</string><string>--port</string><string>{port}</string>\n"
        f"    <string>--provider</string><string>{provider}</string>\n"
        "  </array>\n"
        "  <key>RunAtLoad</key><true/><key>KeepAlive</key><true/>\n"
        f"  <key>StandardOutPath</key><string>{log_dir / 'autostart.log'}</string>\n"
        f"  <key>StandardErrorPath</key><string>{log_dir / 'autostart.log'}</string>\n"
        "</dict></plist>\n"
    )


def render_windows_startup_bat(python_exe: Path, port: int, provider: str) -> str:
    return (
        "@echo off\r\n"
        f'cd /d "{ROOT_DIR}"\r\n'
        f'start /min "" "{python_exe}" -m web.connect_gpu --daemon --persist-token --port {port} --provider {provider}\r\n'
    )


def install_autostart(port: int, provider: str, cli_token: str | None, config_dir: Path) -> None:
    token = resolve_token(cli_token, persist=True, no_auth=False, config_dir=config_dir)
    py_exe = Path(sys.executable)
    log_dir = config_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    if sys.platform.startswith("linux"):
        unit_dir = Path.home() / ".config" / "systemd" / "user"
        unit_dir.mkdir(parents=True, exist_ok=True)
        unit_path = unit_dir / SYSTEMD_UNIT_NAME
        unit_path.write_text(render_systemd_unit(py_exe, port, provider), encoding="utf-8")
        subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
        subprocess.run(["systemctl", "--user", "enable", "--now", SYSTEMD_UNIT_NAME], check=True)
        subprocess.run(["loginctl", "enable-linger", os.getenv("USER", "")], capture_output=True, text=True)
        print(f"Автозапуск установлен (systemd --user): {unit_path}")
    elif sys.platform == "darwin":
        plist_dir = Path.home() / "Library" / "LaunchAgents"
        plist_dir.mkdir(parents=True, exist_ok=True)
        plist_path = plist_dir / f"{MAC_PLIST_LABEL}.plist"
        plist_path.write_text(render_macos_plist(py_exe, port, provider, log_dir), encoding="utf-8")
        subprocess.run(["launchctl", "unload", str(plist_path)], capture_output=True)
        subprocess.run(["launchctl", "load", "-w", str(plist_path)], check=True)
        print(f"Автозапуск установлен (LaunchAgent): {plist_path}")
    elif sys.platform == "win32":
        startup_dir = Path(os.getenv("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"
        startup_dir.mkdir(parents=True, exist_ok=True)
        bat_path = startup_dir / "PiLabGpuBridge.cmd"
        bat_path.write_text(render_windows_startup_bat(py_exe, port, provider), encoding="utf-8")
        print(f"Автозапуск установлен (Windows Startup): {bat_path}")
    else:
        raise RuntimeError(f"Автозапуск не поддерживается на платформе {platform.system()}")
    print(f"Постоянный токен сохранён в {config_dir / 'bridge.env'}: {token}")
    time.sleep(2.5)
    print_status(config_dir)


def uninstall_autostart() -> None:
    if sys.platform.startswith("linux"):
        unit_path = Path.home() / ".config" / "systemd" / "user" / SYSTEMD_UNIT_NAME
        subprocess.run(["systemctl", "--user", "disable", "--now", SYSTEMD_UNIT_NAME], capture_output=True)
        if unit_path.exists():
            unit_path.unlink()
        subprocess.run(["systemctl", "--user", "daemon-reload"], capture_output=True)
        print("Автозапуск systemd --user удалён.")
    elif sys.platform == "darwin":
        plist_path = Path.home() / "Library" / "LaunchAgents" / f"{MAC_PLIST_LABEL}.plist"
        if plist_path.exists():
            subprocess.run(["launchctl", "unload", str(plist_path)], capture_output=True)
            plist_path.unlink()
        print("Автозапуск macOS LaunchAgent удалён.")
    elif sys.platform == "win32":
        bat_path = Path(os.getenv("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup" / "PiLabGpuBridge.cmd"
        if bat_path.exists():
            bat_path.unlink()
        print("Скрипт автозапуска Windows Startup удалён.")


def print_status(config_dir: Path) -> int:
    status_path = config_dir / "status.json"
    if not status_path.exists():
        print(f"Файл состояния не найден ({status_path}). Мост сейчас не запущен.")
        return 1
    data = json.loads(status_path.read_text(encoding="utf-8"))
    ok, health, _ = probe_http_health(data.get("local_url", "http://127.0.0.1:8000"), token=data.get("token", ""), check_cors_preflight=False, timeout=2.0)
    print(f"Состояние моста:  {'ОНЛАЙН' if ok else 'ОФФЛАЙН (устаревший status.json)'}")
    print(f"GPU / устройство: {(health or {}).get('gpu_name') or data.get('gpu_name') or 'неизвестно'}")
    print(f"Провайдер:        {data.get('provider')}")
    print(f"Локальный URL:    {data.get('local_url')}")
    print(f"Внешний URL:      {data.get('public_url') or '—'}")
    print(f"Токен:            {data.get('token') or '(отключён)'}")
    print(f"Magic Link:       {data.get('magic_link')}")
    print(f"Локальная ссылка: {data.get('local_magic_link')}")
    return 0 if ok else 1


def render_qr_ascii(text: str) -> str | None:
    if not text or not shutil.which("qrencode"):
        return None
    res = subprocess.run(["qrencode", "-t", "ANSIUTF8", "-m", "1", text], capture_output=True, text=True, timeout=3.0)
    return res.stdout.rstrip() if res.returncode == 0 and res.stdout.strip() else None


def ensure_ssh_key(ssh_dir: Path | None = None) -> tuple[Path, bool]:
    target_dir = ssh_dir or (Path.home() / ".ssh")
    target_dir.mkdir(parents=True, exist_ok=True)
    if sys.platform != "win32":
        os.chmod(target_dir, 0o700)
    key_path = target_dir / "id_ed25519"
    pub_path = target_dir / "id_ed25519.pub"
    if pub_path.exists():
        return pub_path, False
    if not shutil.which("ssh-keygen"):
        raise RuntimeError("Утилита ssh-keygen не найдена в PATH.")
    subprocess.run(["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(key_path), "-C", "pi-predictability-lab"], check=True, capture_output=True, text=True)
    return pub_path, True


def _print_banner(site_url: str, local_url: str, public_url: str | None, provider: str, token: str, health: dict[str, Any] | None, notes: list[str], show_qr: bool = True) -> None:
    gpu_label = (health or {}).get("gpu_name", "GPU/CPU")
    vram = (health or {}).get("vram_gb")
    vram_str = f" ({vram} GB VRAM)" if vram else ""
    local_link = build_magic_link(site_url, local_url, token)
    print("\n" + "=" * 68)
    print(f"  GPU-МОСТ ГОТОВ | {gpu_label}{vram_str} | Провайдер: {provider}")
    print("=" * 68)
    print(f"  Локальный адрес:   {local_url}")
    print(f"  1-клик (этот ПК):  {local_link}")
    qr_target = local_link
    if public_url:
        magic = build_magic_link(site_url, public_url, token)
        qr_target = magic
        print(f"  Публичный туннель: {public_url}")
        print(f"  1-клик (другой ПК): {magic}")
    else:
        print("  Публичный туннель: не активен (работает локальный режим)")
    print(f"  Токен доступа:     {token or '(отключён, небезопасно для туннеля!)'}")
    if notes:
        print("  Пропущенные провайдеры:")
        for n in notes:
            print(f"    - {n}")
    if show_qr:
        qr_art = render_qr_ascii(qr_target)
        if qr_art:
            print("-" * 68)
            print("  QR для быстрого открытия ссылки на другом устройстве:")
            print(qr_art)
    print("=" * 68)
    print("  Остановка: Ctrl+C | Статус в другом окне: ./connect_gpu.sh --status\n")


def run_bridge(args: argparse.Namespace) -> int:
    config_dir = get_config_dir()
    log_dir = config_dir / "logs"
    status_path = config_dir / "status.json"
    site_url = args.site_url.strip() or os.getenv("PI_LAB_SITE_URL", DEFAULT_SITE_URL).strip()
    site_origin = f"{urllib.parse.urlparse(site_url).scheme}://{urllib.parse.urlparse(site_url).netloc}"
    env_cfg = load_env_file(config_dir / "bridge.env")

    token = resolve_token(args.token, persist=args.persist_token, no_auth=args.no_auth, config_dir=config_dir)
    if args.provider != "local" and not token:
        print("Внимание: запуск публичного туннеля с --no-auth разрешит запросы всем по ссылке!")
    tuna_sub = (args.subdomain or os.getenv("TUNA_SUBDOMAIN", "") or env_cfg.get("TUNA_SUBDOMAIN", "")).strip()
    cf_token = (os.getenv("CLOUDFLARE_TUNNEL_TOKEN", "") or env_cfg.get("CLOUDFLARE_TUNNEL_TOKEN", "")).strip()
    provider = args.provider or env_cfg.get("PI_LAB_PROVIDER", "auto")

    uvicorn_proc: subprocess.Popen[str] | None = None
    tunnel_sess: TunnelSession | None = None
    stop_requested = False

    def _handle_sig(_sig: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    try:
        print(f"[1/3] Запускаю GPU-сервер на 127.0.0.1:{args.port}...")
        uvicorn_proc, reused, _ = start_uvicorn(args.port, token, log_dir)
        local_url = f"http://127.0.0.1:{args.port}"
        _, health, _ = probe_http_health(local_url, token=token, check_cors_preflight=False, timeout=2.0)

        print(f"[2/3] Подбираю бесплатный HTTPS-туннель (режим: {provider})...")
        tunnel_sess, notes = open_best_tunnel(provider, args.port, token, site_origin, tuna_sub, cf_token, log_dir)
        public_url = tunnel_sess.public_url if tunnel_sess else None
        active_provider = tunnel_sess.provider if tunnel_sess else "local"

        print("[3/3] Фиксирую состояние и ссылки автоподключения...")
        magic = build_magic_link(site_url, public_url or local_url, token)
        local_magic = build_magic_link(site_url, local_url, token)
        reconnects = 0
        write_status_file(status_path, {
            "status": "ok", "pid": os.getpid(), "provider": active_provider, "local_url": local_url,
            "public_url": public_url, "token": token, "magic_link": magic, "local_magic_link": local_magic,
            "gpu_name": (health or {}).get("gpu_name"), "reconnect_count": reconnects,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })
        _print_banner(site_url, local_url, public_url, active_provider, token, health, notes, show_qr=(not args.no_qr and not args.daemon))

        if args.open and not args.daemon:
            webbrowser.open(magic if public_url else local_magic)

        last_remote_probe = time.monotonic()
        while not stop_requested:
            time.sleep(2.0)
            if uvicorn_proc is not None and uvicorn_proc.poll() is not None:
                print("FastAPI завершился неожиданно — перезапускаю сервер...")
                uvicorn_proc, _, _ = start_uvicorn(args.port, token, log_dir)
            tunnel_dead = tunnel_sess is not None and tunnel_sess.process is not None and tunnel_sess.process.poll() is not None
            need_remote_check = tunnel_sess is not None and (time.monotonic() - last_remote_probe >= 45.0)
            if not tunnel_dead and need_remote_check:
                last_remote_probe = time.monotonic()
                ok_rem, _, _ = probe_http_health(tunnel_sess.public_url, token=token, site_origin=site_origin, check_cors_preflight=False, timeout=5.0)
                tunnel_dead = not ok_rem
            if tunnel_dead and not stop_requested:
                print("Туннель оборвался (лимит/сеть) — переподключаю без перезагрузки весов GPU...")
                close_tunnel_session(tunnel_sess)
                tunnel_sess, r_notes = open_best_tunnel(provider, args.port, token, site_origin, tuna_sub, cf_token, log_dir)
                public_url = tunnel_sess.public_url if tunnel_sess else None
                active_provider = tunnel_sess.provider if tunnel_sess else "local"
                reconnects += 1
                magic = build_magic_link(site_url, public_url or local_url, token)
                write_status_file(status_path, {
                    "status": "ok", "pid": os.getpid(), "provider": active_provider, "local_url": local_url,
                    "public_url": public_url, "token": token, "magic_link": magic, "local_magic_link": local_magic,
                    "gpu_name": (health or {}).get("gpu_name"), "reconnect_count": reconnects,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                })
                _print_banner(site_url, local_url, public_url, active_provider, token, health, r_notes, show_qr=(not args.no_qr and not args.daemon))
                last_remote_probe = time.monotonic()
        return 0
    finally:
        close_tunnel_session(tunnel_sess)
        if uvicorn_proc is not None:
            _terminate_proc(uvicorn_proc)
        if status_path.exists():
            try:
                cur = json.loads(status_path.read_text(encoding="utf-8"))
                cur["status"] = "stopped"
                cur["updated_at"] = datetime.now(timezone.utc).isoformat()
                write_status_file(status_path, cur)
            except (OSError, json.JSONDecodeError) as exc:
                print(f"[connect_gpu] Не удалось обновить status.json: {exc}", file=sys.stderr)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Кроссплатформенный запуск BYO-GPU моста и туннелей Pi-Predictability-Lab")
    p.add_argument("legacy_token", nargs="?", help="Опциональный токен доступа (обратная совместимость)")
    p.add_argument("--token", default="", help="Задать свой LAB_API_TOKEN")
    p.add_argument("--no-auth", action="store_true", help="Отключить токен (только для --local)")
    p.add_argument("--persist-token", action="store_true", help="Сохранять сгенерированный токен в bridge.env")
    p.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")), help="Локальный порт FastAPI (по умолч. 8000)")
    p.add_argument("--provider", choices=["auto", "tuna", "cloudflared", "tailscale", "ngrok", "ssh", "local"], default="auto")
    p.add_argument("--local", action="store_true", help="Запустить только локально без внешнего туннеля")
    p.add_argument("--subdomain", default="", help="Свой поддомен Tuna (только если доступен в вашей подписке)")
    p.add_argument("--site-url", default=DEFAULT_SITE_URL, help="URL сайта для генерации 1-клик Magic Link")
    p.add_argument("--open", action="store_true", help="Сразу открыть Magic Link в браузере")
    p.add_argument("--no-qr", action="store_true", help="Не печатать QR-код в терминале")
    p.add_argument("--setup-ssh-key", action="store_true", help="Проверить/создать ~/.ssh/id_ed25519 для стабильных доменов localhost.run")
    p.add_argument("--daemon", action="store_true", help="Тихий фоновый режим для служб автозапуска")
    p.add_argument("--install-autostart", action="store_true", help="Установить фоновый автозапуск моста при старте ОС")
    p.add_argument("--uninstall-autostart", action="store_true", help="Удалить автозапуск моста")
    p.add_argument("--status", action="store_true", help="Показать текущее состояние и активную Magic Link")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.local:
        args.provider = "local"
    if not args.token and args.legacy_token:
        args.token = args.legacy_token
    config_dir = get_config_dir()
    if args.status:
        return print_status(config_dir)
    if args.setup_ssh_key:
        pub_path, created = ensure_ssh_key()
        pub_key = pub_path.read_text(encoding="utf-8").strip()
        print(f"SSH-ключ ({'создан' if created else 'уже есть'}): {pub_path}")
        print(pub_key)
        print("Для постоянного бесплатного домена добавьте этот публичный ключ в https://admin.localhost.run/")
        return 0
    if args.uninstall_autostart:
        uninstall_autostart()
        return 0
    if args.install_autostart:
        install_autostart(args.port, args.provider, args.token, config_dir)
        return 0
    try:
        return run_bridge(args)
    except RuntimeError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
