# Тесты оркестратора connect_gpu: парсинг туннелей, Magic Link, fallback без подписки и автозапуск
from pathlib import Path
import urllib.parse

import pytest

from web.connect_gpu import (
    TunnelSession,
    build_magic_link,
    ensure_ssh_key,
    extract_tunnel_url,
    load_env_file,
    open_best_tunnel,
    probe_http_health,
    render_macos_plist,
    render_qr_ascii,
    render_systemd_unit,
    render_windows_startup_bat,
    resolve_token,
    save_env_file,
)


def test_extract_tunnel_urls_and_ignore_banner_noise() -> None:
    tuna_log = (
        '\x1b[32mtime="00:11:27" level=info msg="Your permanent free domain: foo.a.tuna.free"\n'
        'time="00:11:28" level=info msg="Forwarding https://abc12-1-2-3.a.2na.am -> 127.0.0.1:8000"\n'
    )
    assert extract_tunnel_url("tuna", tuna_log) == "https://abc12-1-2-3.a.2na.am"

    cf_log = "2026-12-02 INF |  https://demo-pi-lab.trycloudflare.com  |\n"
    assert extract_tunnel_url("cloudflared", cf_log) == "https://demo-pi-lab.trycloudflare.com"

    # Баннер localhost.run с admin.localhost.run не должен перехватываться как URL туннеля
    ssh_banner = "To set up and manage custom domains go to https://admin.localhost.run/\n"
    assert extract_tunnel_url("ssh", ssh_banner) is None
    ssh_real = "ab12cd34ef56.lhr.life tunneled with tls termination, https://ab12cd34ef56.lhr.life\n"
    assert extract_tunnel_url("ssh", ssh_real) == "https://ab12cd34ef56.lhr.life"
    ssh_app = "80a3c19e9d4736.app.lhr.life tunneled with tls termination, https://80a3c19e9d4736.app.lhr.life\n"
    assert extract_tunnel_url("ssh", ssh_app) == "https://80a3c19e9d4736.app.lhr.life"

    ngrok_log = "t=2026-12-02 msg=\"started tunnel\" url=https://a1b2-93-176.ngrok-free.app\n"
    assert extract_tunnel_url("ngrok", ngrok_log) == "https://a1b2-93-176.ngrok-free.app"


def test_magic_link_keeps_token_in_fragment_only() -> None:
    link = build_magic_link(
        "https://w0rsty.github.io/Pi-Predictability-Lab/",
        "https://demo-tunnel.a.2na.am/",
        "pi-secret-99",
    )
    parsed = urllib.parse.urlparse(link)
    assert parsed.query == ""
    frag = urllib.parse.parse_qs(parsed.fragment)
    assert frag["gpu"] == ["https://demo-tunnel.a.2na.am"]
    assert frag["token"] == ["pi-secret-99"]


def test_env_persistence_and_token_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LAB_API_TOKEN", raising=False)
    tok1 = resolve_token(None, persist=True, no_auth=False, config_dir=tmp_path)
    assert tok1.startswith("pi-") and len(tok1) >= 10
    tok2 = resolve_token(None, persist=True, no_auth=False, config_dir=tmp_path)
    assert tok1 == tok2

    env_path = tmp_path / "bridge.env"
    loaded = load_env_file(env_path)
    assert loaded["LAB_API_TOKEN"] == tok1
    loaded["TUNA_SUBDOMAIN"] = "custom-sub"
    save_env_file(env_path, loaded)
    assert load_env_file(env_path)["TUNA_SUBDOMAIN"] == "custom-sub"
    assert resolve_token(None, persist=False, no_auth=True, config_dir=tmp_path) == ""


def test_autostart_unit_rendering(tmp_path: Path) -> None:
    py = Path("/opt/venv/bin/python")
    unit = render_systemd_unit(py, port=8005, provider="auto")
    assert "ExecStart=\"/opt/venv/bin/python\" -m web.connect_gpu --daemon --persist-token --port 8005 --provider auto" in unit
    assert "Restart=always" in unit

    plist = render_macos_plist(py, port=8005, provider="cloudflared", log_dir=tmp_path)
    assert "<string>--daemon</string>" in plist and "<string>8005</string>" in plist

    bat = render_windows_startup_bat(Path("C:/PiLab/venv/Scripts/python.exe"), port=8000, provider="auto")
    assert "--daemon --persist-token --port 8000 --provider auto" in bat


def test_open_best_tunnel_falls_back_cleanly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake_tailscale(*_a):
        calls.append("tailscale")
        return None, "tailscale не активен"

    def fake_ssh(*_a):
        calls.append("ssh")
        return None, "ssh недоступен"

    def fake_cf(*_a):
        calls.append("cloudflared")
        return TunnelSession(provider="cloudflared", public_url="https://ok.trycloudflare.com", process=None, extra={}), ""

    monkeypatch.setattr("web.connect_gpu._try_tailscale", fake_tailscale)
    monkeypatch.setattr("web.connect_gpu._try_ssh", fake_ssh)
    monkeypatch.setattr("web.connect_gpu._try_cloudflared", fake_cf)

    sess, notes = open_best_tunnel(
        provider="auto",
        port=8000,
        token="pi-abc",
        site_origin="https://w0rsty.github.io",
        tuna_subdomain="",
        cf_token="",
        log_dir=tmp_path,
    )
    assert sess is not None and sess.provider == "cloudflared"
    assert sess.public_url == "https://ok.trycloudflare.com"
    assert calls == ["tailscale", "ssh", "cloudflared"]
    assert len(notes) == 2

    sess_local, local_notes = open_best_tunnel("local", 8000, "pi-abc", "https://w0rsty.github.io", "", "", tmp_path)
    assert sess_local is None and local_notes == []


def test_probe_http_health_rejects_html_interstitial(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeRes:
        def __init__(self, status: int, content_type: str, body: bytes):
            self.status = status
            self.headers = {"Content-Type": content_type}
            self._body = body

        def read(self) -> bytes:
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    def fake_urlopen(req, timeout=4.0):
        if req.get_method() == "OPTIONS":
            return FakeRes(200, "text/plain", b"")
        return FakeRes(200, "text/html; charset=utf-8", b"<html>Tuna Warning</html>")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    ok, _, err = probe_http_health("https://fake.2na.am", token="pi-123")
    assert ok is False
    assert "OPTIONS" in err or "Access-Control-Allow-Origin" in err

    class FakeCorsOptRes(FakeRes):
        def __init__(self):
            super().__init__(200, "text/plain", b"")
            self.headers = {"Content-Type": "text/plain", "Access-Control-Allow-Origin": "https://w0rsty.github.io"}

    def fake_urlopen_html_get(req, timeout=4.0):
        if req.get_method() == "OPTIONS":
            return FakeCorsOptRes()
        return FakeRes(200, "text/html; charset=utf-8", b"<html>Tuna Warning</html>")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen_html_get)
    ok2, _, err2 = probe_http_health("https://fake.2na.am", token="pi-123")
    assert ok2 is False
    assert "HTML" in err2 or "вместо JSON" in err2


def test_qr_and_ssh_key_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ssh_dir = tmp_path / ".ssh"
    pub_path, created = ensure_ssh_key(ssh_dir=ssh_dir)
    assert created is True and pub_path.exists()
    pub_text = pub_path.read_text(encoding="utf-8")
    assert pub_text.startswith("ssh-ed25519 ")

    # Повторный вызов не перезаписывает существующий ключ
    pub_path_2, created_2 = ensure_ssh_key(ssh_dir=ssh_dir)
    assert created_2 is False and pub_path_2 == pub_path
    assert pub_path_2.read_text(encoding="utf-8") == pub_text

    monkeypatch.setattr("shutil.which", lambda _cmd: None)
    assert render_qr_ascii("https://w0rsty.github.io/Pi-Predictability-Lab/") is None
