"""
Eventide Backend
================
The backbone process of an eventide payload: serves the dashboard UI and
OSM tile proxy, exposes the control/file APIs, hosts the module manager
(/api/modules/*), and proxies supervisord's XML-RPC endpoint.

This process CAN serve the full frontend itself (HTML at / plus an OSM
tile proxy at /tiles/), which is handy when talking to the device
directly (field laptop, local network).  For data-constrained links the
decoupled frontend server (frontend.py) is still preferred: it keeps
HTML/tile bandwidth off the link — see eventide.nginx.

Module network locations are NOT hardcoded in nginx.  TCP ports for module
sockets are allocated by this server (see --port-pool) at install time —
copies of copyable programs get their own ports when created — and any HTTP
service a module exposes is reachable through the generic proxy

  /proxy/<module>/<socket>/<upstream path>          →  127.0.0.1:<allocated port>/<upstream path>
  /proxy/<module>/copy/<cid>/<socket>/<upstream…>   →  same, for one copy of a copyable program

resolved from the installed-modules registry at request time.  nginx only
fronts this process (location /) and the base playback server (/playback/).

Usage:
    pip install flask
    python eventide.py \\
        --recordings-dir /tmp/evk4_raw \\
        --viewfinder-bin ./target/release/viewfinder \\
        --replay-bin     ./target/release/replay

Then open http://localhost:5000  (or via nginx at http://<host>/)
"""

import argparse
import glob
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
import zipfile
import zoneinfo
from datetime import datetime, timezone
from pathlib import Path

import requests as _http

from flask import (
    Flask,
    Response,
    abort,
    jsonify,
    make_response,
    request,
    send_file,
    send_from_directory,
)

app = Flask(__name__, static_folder=None)

# ── CORS — allow the frontend server (any origin) to call the API ─────────────
# The dashboard HTML can be served two ways: by this process (same-origin —
# CORS irrelevant) or by the decoupled frontend server, in which case the
# browser makes cross-origin requests here.  We allow all origins because the
# frontend host/port is not known at deploy time.  If you want to restrict
# this, set ALLOWED_ORIGIN in the environment or hardcode it below.
_ALLOWED_ORIGIN = os.environ.get("ALLOWED_ORIGIN", "*")

@app.after_request
def add_cors(response):
    response.headers["Access-Control-Allow-Origin"]  = _ALLOWED_ORIGIN
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, PATCH, DELETE, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response

@app.route("/", defaults={"path": ""}, methods=["OPTIONS"])
@app.route("/<path:path>",             methods=["OPTIONS"])
def cors_preflight(path=""):
    resp = app.make_default_options_response()
    resp.headers["Access-Control-Allow-Origin"]  = _ALLOWED_ORIGIN
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, PATCH, DELETE, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return resp

# ── Frontend: dashboard HTML + OSM tile proxy ─────────────────────────────────
# eventide.py can serve the whole UI itself for direct/standalone access.
# When the page is loaded from here, the browser's relative API/stream/tile
# URLs resolve to this process (or the nginx vhost in front of it) — no
# backend IP needs to be configured in the UI.  The tile proxy is the same
# one the decoupled frontend.py runs; keep in mind that tiles served from
# here cross the device's link, so constrained-link deployments should keep
# using frontend.py for the page.

@app.route("/")
def index():
    html_path = Path(cfg.get("html_file", "dashboard.html")).resolve()
    if not html_path.exists():
        return (
            "dashboard.html not found. "
            "Pass --html-file or place it alongside eventide.py."
        ), 404
    return send_file(html_path, mimetype="text/html")


# Browser tab icon (generated from docs/branding/eventide-favicon.svg).
@app.route("/favicon.svg")
def favicon():
    return send_file(Path(__file__).resolve().with_name("favicon.svg"),
                     mimetype="image/svg+xml", max_age=86400)


# Standalone touchscreen kiosk UI — a separate, purpose-built page for the
# local digicam-style display (see config/setup-display.sh), hard-wired to
# the evk-datalogger and basler-camera modules. Does not replace / is not
# linked from the main dashboard; served independently at its own path.
@app.route("/kiosk")
def kiosk_page():
    html_path = Path(cfg.get("kiosk_html_file", "kiosk.html")).resolve()
    if not html_path.exists():
        return (
            "kiosk.html not found. "
            "Pass --kiosk-html-file or place it alongside eventide.py."
        ), 404
    return send_file(html_path, mimetype="text/html")


# In-memory tile cache: (z, x, y) → bytes.  Fine for a single-user dashboard.
_tile_cache: dict[tuple, bytes] = {}
_tile_lock  = threading.Lock()

_OSM_BASE    = "https://tile.openstreetmap.org"
# OSM tile usage policy: identify the app with a real User-Agent (with a contact
# URL/email) and do NOT spoof the Referer.  Override the contact via env.
_OSM_CONTACT = os.environ.get("EVENTIDE_TILE_CONTACT",
                              "https://github.com/Y2Kmeltdown/eventide")
_OSM_HEADERS = {
    "User-Agent": f"Eventide-Dashboard/1.0 ({_OSM_CONTACT})",
}

# Disk-backed tile cache so tiles survive restarts (avoids refetch bursts).
_TILE_DIR = Path(os.environ.get("EVENTIDE_TILE_CACHE",
                                Path.home() / ".cache" / "eventide" / "tiles"))


def _tile_disk_path(z, x, y) -> Path:
    return _TILE_DIR / str(z) / str(x) / f"{y}.png"


def _tile_disk_read(z, x, y):
    try:
        return _tile_disk_path(z, x, y).read_bytes()
    except OSError:
        return None


def _tile_disk_write(z, x, y, data: bytes) -> None:
    try:
        p = _tile_disk_path(z, x, y)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(p)
    except OSError:
        pass


@app.route("/tiles/<int:z>/<int:x>/<int:y>.png")
def tile_proxy(z, x, y):
    key = (z, x, y)
    with _tile_lock:
        cached = _tile_cache.get(key)
    if not cached:
        cached = _tile_disk_read(z, x, y)
        if cached:
            with _tile_lock:
                if len(_tile_cache) >= 4000:
                    del _tile_cache[next(iter(_tile_cache))]
                _tile_cache[key] = cached
    if cached:
        resp = make_response(cached)
        resp.headers["Content-Type"]  = "image/png"
        resp.headers["Cache-Control"] = "public, max-age=2592000"  # 30 days
        resp.headers["X-Tile-Cache"]  = "HIT"
        return resp

    try:
        upstream = _http.get(f"{_OSM_BASE}/{z}/{x}/{y}.png",
                             headers=_OSM_HEADERS, timeout=8)
        if upstream.status_code != 200:
            abort(upstream.status_code)
    except _http.exceptions.RequestException:
        abort(502)

    data = upstream.content
    with _tile_lock:
        # Evict oldest entry over 4 000 tiles (~250 MB).
        if len(_tile_cache) >= 4000:
            del _tile_cache[next(iter(_tile_cache))]
        _tile_cache[key] = data
    _tile_disk_write(z, x, y, data)

    resp = make_response(data)
    resp.headers["Content-Type"]  = upstream.headers.get("Content-Type", "image/png")
    resp.headers["Cache-Control"] = "public, max-age=2592000"
    resp.headers["X-Tile-Cache"]  = "MISS"
    return resp

# ── Global process state ──────────────────────────────────────────────────────

proc_lock = threading.Lock()

# Managed viewfinder processes keyed by mode
viewfinders: dict[str, subprocess.Popen | None] = {"live": None}


# Current configs (persisted so the UI can reflect them)
vf_configs: dict[str, dict] = {
    "live": {"fps": 50, "quality": 80, "width": 1280, "height": 720},
}

# Per-camera stream configs (sent to hardware/mjpeg process)
stream_configs: dict[str, dict] = {
    "evk":   {"quality": 80, "width": 1280, "height": 720},
    "picam": {"quality": 80, "width": 1280, "height": 720},
    "ircam": {"quality": 80, "width": 1280, "height": 720},
}

# Config (populated in main)
cfg: dict = {}

# ── System-wide settings ──────────────────────────────────────────────────────
# Editable from the dashboard SETTINGS tab. Persisted to disk so values survive
# backend restarts. New keys can be added freely; the UI only sends values that
# the user actually changed.

DEFAULT_SETTINGS = {
    "ui_refresh_interval_ms": 5000,
    "default_playback_speed": 1.0,
    # timezone and hostname are NOT stored here — the OS (timedatectl /
    # hostnamectl) is the single source of truth, so GET /api/settings
    # reports them live (current_timezone()/current_hostname()) and POST
    # applies changes directly via those tools instead of persisting a
    # value that could drift from whatever the system actually has. See
    # _set_timezone()/_set_hostname() below.
    # None = no override, use the --recordings-dir the backend was started
    # with (cfg["recordings_dir"]). See current_recordings_dir().
    "recordings_dir": None,
    # Free-space percent below which GET /api/settings reports
    # recordings_dir_low_disk: true.
    "low_disk_warn_pct": 10,
    # Age-based retention: recordings_days is the cutoff (None = no cutoff
    # configured); retention_enabled is the separate, explicit opt-in that
    # actually turns on automatic deletion — see retention_sweep_loop().
    # GET /api/retention/preview works regardless of retention_enabled, so a
    # dry run never requires opting in first.
    "retention_days": None,
    "retention_enabled": False,
    # Hardware watchdog (I2C, see _watchdog_i2c_write/_push_watchdog_config_to_mcu
    # below) — the Pi-side values here are the durable source of truth; the MCU
    # itself has no flash/EEPROM and forgets everything on a real power loss, so
    # these get re-pushed to it over I2C on every backend startup.
    "watchdog_enabled": True,
    "watchdog_wait_secs": 60,
    "watchdog_cycle_secs": 1,
    "watchdog_recovery_secs": 120,
    # Touchscreen kiosk UI prefs (code/kiosk.html) — persisted here rather than
    # in the browser's own localStorage so they survive a Chromium profile
    # reset/reflash and are the same regardless of which screen is attached.
    "kiosk_main_cam": "evk",
    "kiosk_duration_secs": 30,
    # Last-set camera/lens settings from the kiosk, re-applied whenever the
    # module comes up — see "Camera profile" below. Shape:
    # {cam_id: {"target": {module, socket, get, put, method}, "values": {key: value}}}
    "camera_profile": {},
}

_settings: dict = {}
_settings_lock = threading.Lock()


def settings_path() -> Path:
    return Path(cfg.get("settings_file", "/usr/local/eventide/data/settings.json"))


def load_settings() -> dict:
    path = settings_path()
    if not path.exists():
        return dict(DEFAULT_SETTINGS)
    try:
        data = json.loads(path.read_text())
        if isinstance(data, dict):
            merged = dict(DEFAULT_SETTINGS)
            merged.update(data)
            return merged
    except (json.JSONDecodeError, OSError):
        pass
    return dict(DEFAULT_SETTINGS)


def save_settings(data: dict) -> None:
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(path, json.dumps(data, indent=2) + "\n")


def current_recordings_dir() -> str:
    """The effective recordings root: the user's saved override if one is
    set, else the --recordings-dir this process was started with. Read this
    (not cfg["recordings_dir"] directly) anywhere recordings actually get
    written or listed, so a settings change takes effect without a backend
    restart."""
    override = (_settings or {}).get("recordings_dir")
    return override if isinstance(override, str) and override else cfg["recordings_dir"]


def _validate_recordings_dir(value) -> str | None:
    """None if `value` is a usable recordings directory, else an error
    message. Deliberately strict (must already exist and be writable) —
    see the SETTINGS tab: refusing an unmounted/typo'd path here is safer
    than silently creating it wherever the path happens to resolve."""
    if not isinstance(value, str) or not value.strip():
        return "recordings_dir must be a non-empty path"
    p = Path(value)
    if not p.is_absolute():
        return "recordings_dir must be an absolute path"
    if not p.is_dir():
        return f"directory does not exist: {value}"
    if not os.access(p, os.W_OK):
        return f"directory is not writable: {value}"
    return None


def _redirect_modules_to(new_dir: str) -> list[str]:
    """After the recordings directory changes: create every installed
    module's recordings subdirectory under the new root, re-render each
    module's supervisor conf (so its program command line picks up the new
    path — see render_placeholders()), and reapply once. Mirrors the
    save+re-render+reapply sequence /api/modules/<name>/args already uses.
    Returns the names of modules whose conf was rewritten."""
    registry = load_registry()
    redirected: list[str] = []
    for name, entry in registry.get("modules", {}).items():
        manifest = entry.get("manifest", {})
        touched = False

        sub = manifest.get("recordings_subdir")
        if isinstance(sub, str) and sub:
            (Path(new_dir) / sub).mkdir(parents=True, exist_ok=True)
            touched = True

        for p in manifest.get("programs", []):
            if not isinstance(p, dict) or "name" not in p:
                continue
            for cid in ((entry.get("copies") or {}).get(p["name"])) or {}:
                csub = _copy_recordings_subdir(manifest, p, cid)
                if csub:
                    (Path(new_dir) / csub).mkdir(parents=True, exist_ok=True)
                    touched = True

        if touched:
            _render_module_conf(name, entry)
            redirected.append(name)

    if redirected:
        save_registry(registry)
        err = _supervisor_reread_update()
        if err:
            raise OSError(err)
    return redirected


# ── Hostname / timezone ────────────────────────────────────────────────────────
# Both hook into systemd tools (hostnamectl/timedatectl) rather than being
# stored settings — the OS is the single source of truth, so GET always
# reports live values and POST applies changes directly, the same "OS state,
# not a settings.json value" shape as current_recordings_dir() above.

_HOSTNAME_RE = re.compile(r"^[a-zA-Z0-9]([a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?$")


def current_hostname() -> str:
    try:
        name = Path("/etc/hostname").read_text().strip()
        if name:
            return name
    except OSError:
        pass
    return socket.gethostname()


def _validate_hostname(value) -> str | None:
    if not isinstance(value, str) or not value:
        return "hostname must be a non-empty string"
    if len(value) > 63:
        return "hostname must be 63 characters or fewer"
    if not _HOSTNAME_RE.match(value):
        return "hostname may only contain letters, digits and hyphens, and can't start or end with a hyphen"
    return None


def _set_hostname(new_name: str) -> tuple[bool, str | None]:
    """Apply a new static hostname via hostnamectl, and best-effort fix up
    the 127.0.1.1 line in /etc/hosts — hostnamectl doesn't touch it, but a
    stale entry there is a classic cause of a slow/broken `sudo` on
    Debian-family systems afterward. Returns (True, None) on full success,
    (True, warning) if the hostname changed but the /etc/hosts tidy-up
    failed, or (False, error) if hostnamectl itself failed."""
    if not shutil.which("hostnamectl"):
        return False, "hostnamectl not found — is this a systemd-based OS?"
    old_name = current_hostname()
    try:
        subprocess.run(["hostnamectl", "set-hostname", new_name],
                        check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        return False, f"hostnamectl failed: {(exc.stderr or '').strip() or exc}"

    try:
        hosts_path = Path("/etc/hosts")
        if hosts_path.exists() and old_name:
            lines = hosts_path.read_text().splitlines()
            changed = False
            for i, line in enumerate(lines):
                parts = line.split()
                if parts and parts[0] == "127.0.1.1" and old_name in parts:
                    lines[i] = " ".join(new_name if p == old_name else p for p in parts)
                    changed = True
            if changed:
                _atomic_write(hosts_path, "\n".join(lines) + "\n")
    except OSError as exc:
        return True, f"hostname changed, but failed to update /etc/hosts (may need a manual fix): {exc}"
    return True, None


def current_timezone() -> str:
    try:
        tz = Path("/etc/timezone").read_text().strip()
        if tz:
            return tz
    except OSError:
        pass
    try:
        link = Path("/etc/localtime").resolve()
        zoneinfo_root = Path("/usr/share/zoneinfo").resolve()
        return str(link.relative_to(zoneinfo_root))
    except (OSError, ValueError):
        return "UTC"


def _validate_timezone(value) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return "timezone must be a non-empty string"
    try:
        known = zoneinfo.available_timezones()
    except Exception:
        known = None  # tzdata not available for some reason — don't hard-block
    if known and value not in known:
        return f"unknown timezone: {value} (expected an IANA name, e.g. Australia/Sydney)"
    return None


def _set_timezone(new_tz: str) -> tuple[bool, str | None]:
    if not shutil.which("timedatectl"):
        return False, "timedatectl not found — is this a systemd-based OS?"
    try:
        subprocess.run(["timedatectl", "set-timezone", new_tz],
                        check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        return False, f"timedatectl failed: {(exc.stderr or '').strip() or exc}"
    return True, None


# ── Helpers ───────────────────────────────────────────────────────────────────

def kill_proc(proc: subprocess.Popen | None) -> None:
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()


def start_viewfinder(mode: str, params: dict) -> tuple[subprocess.Popen | None, str | None]:
    """Start or restart a viewfinder process for `mode` ('live' or 'replay')."""
    bind_port    = cfg["live_port"]   if mode == "live" else cfg["replay_port"]
    events_sock  = cfg["live_events_socket"] if mode == "live" else cfg["replay_events_socket"]

    cmd = [
        cfg["viewfinder_bin"],
        "--bind",          f"0.0.0.0:{bind_port}",
        "--events-socket", events_sock,
        "--fps",           str(params.get("fps", 50)),
        "--quality",       str(params.get("quality", 80)),
        "--width",         str(params.get("width", 1280)),
        "--height",        str(params.get("height", 720)),
    ]
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return proc, None
    except FileNotFoundError:
        return None, f"viewfinder binary not found: {cfg['viewfinder_bin']}"

# ── Supervisord XML-RPC proxy ─────────────────────────────────────────────────
# Previously the browser hit /supervisor/ via nginx, which set Content-Type:
# text/xml and forwarded to supervisord's RPC2 endpoint.  Now the dashboard is
# cross-origin the browser issues a CORS preflight (OPTIONS) first — and
# supervisord's own HTTP server rejects OPTIONS with a 501, killing the call
# before the real POST ever arrives.
#
# Solution: Flask intercepts /supervisor/ and proxies it itself.  OPTIONS is
# answered immediately with the right CORS headers (handled by the global
# cors_preflight route above), and POST is forwarded server-side to
# supervisord, which never sees the cross-origin problem.

_SUPERVISOR_RPC_URL = os.environ.get(
    "SUPERVISOR_RPC_URL", "http://127.0.0.1:8080/RPC2"
)

@app.route("/supervisor/", methods=["POST", "OPTIONS"])
def supervisor_proxy():
    """Forward XML-RPC calls to supervisord's inet_http_server.

    OPTIONS is handled here explicitly so Flask doesn't 405 it before the
    global cors_preflight catch-all can respond — a 405 on the preflight
    causes the browser to abort the real POST immediately.
    """
    if request.method == "OPTIONS":
        resp = app.make_default_options_response()
        resp.headers["Access-Control-Allow-Origin"]  = _ALLOWED_ORIGIN
        resp.headers["Access-Control-Allow-Methods"] = "POST, OPTIONS"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
        return resp

    body = request.get_data()
    try:
        upstream = _http.post(
            _SUPERVISOR_RPC_URL,
            data=body,
            headers={"Content-Type": "text/xml"},
            timeout=10,
        )
    except _http.exceptions.ConnectionError:
        return (
            '<?xml version="1.0"?><methodResponse><fault><value>'
            '<struct><member><name>faultCode</name><value><int>-1</int></value></member>'
            '<member><name>faultString</name><value><string>'
            'supervisord unreachable'
            '</string></value></member></struct>'
            '</value></fault></methodResponse>',
            502,
            {"Content-Type": "text/xml"},
        )
    return upstream.content, upstream.status_code, {"Content-Type": "text/xml"}

# ── Playback server proxy ─────────────────────────────────────────────────────
# On a real payload nginx fronts the base playback server (/playback/ →
# 127.0.0.1:8084 — see eventide.nginx).  When this process is talked to
# directly instead (a remote frontend pointed at this port, bench installs
# without nginx), /playback/ would 404/405 here.  Forward it so the backend
# behaves identically with or without nginx in front.

_PLAYBACK_UPSTREAM_URL = os.environ.get(
    "PLAYBACK_UPSTREAM_URL", "http://127.0.0.1:8084"
)


def _playback_upstream_url() -> str:
    """Resolve the playback server from the eventide-core module when installed.

    If the default module is registered and has a 'playback' TCP socket, use
    its allocated/declared port. Otherwise fall back to the PLAYBACK_UPSTREAM_URL
    environment variable / default so the proxy keeps working during install or
    when the module is not yet registered.
    """
    try:
        entry = load_registry().get("modules", {}).get("eventide-core")
        if entry:
            for s in entry.get("manifest", {}).get("sockets", []):
                if (
                    isinstance(s, dict)
                    and s.get("name") == "playback"
                    and s.get("type") == "tcp"
                    and isinstance(s.get("port"), int)
                ):
                    return f"http://127.0.0.1:{s['port']}"
    except Exception:
        pass
    return _PLAYBACK_UPSTREAM_URL


@app.route("/playback/", defaults={"rest": ""},
           methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"])
@app.route("/playback/<path:rest>",
           methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"])
def playback_proxy(rest):
    if request.method == "OPTIONS":
        resp = app.make_default_options_response()
        resp.headers["Access-Control-Allow-Origin"]  = _ALLOWED_ORIGIN
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, PATCH, DELETE, OPTIONS"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
        return resp

    url = f"{_playback_upstream_url()}/{rest}"
    if request.query_string:
        url += "?" + request.query_string.decode()
    headers = {
        k: v for k, v in request.headers.items()
        if k.lower() not in _HOP_BY_HOP_HEADERS
    }
    try:
        upstream = _http.request(
            request.method,
            url,
            headers=headers,
            data=request.get_data(),
            stream=True,
            # Connect deadline only — no read deadline, or MJPEG streams die.
            timeout=(5, None),
        )
    except _http.exceptions.ConnectionError:
        return jsonify({"error": "playback server is unreachable"}), 502
    except _http.exceptions.RequestException as exc:
        return jsonify({"error": f"proxy error: {exc}"}), 502

    resp_headers = {
        k: v for k, v in upstream.headers.items()
        if k.lower() not in _HOP_BY_HOP_HEADERS
    }
    return Response(
        upstream.iter_content(chunk_size=64 * 1024),
        status=upstream.status_code,
        headers=resp_headers,
    )

# ── Module socket proxy ───────────────────────────────────────────────────────
# Generic reverse proxy for HTTP services exposed by installed modules.  The
# dashboard resolves module/socket names from /api/modules and calls
#   /proxy/<module>/<socket>/<upstream path>
# which is forwarded to 127.0.0.1:<allocated port>/<upstream path>.  This
# replaces per-module nginx locations: nginx only fronts eventide.py, and a
# module's network location is derived from the registry at request time, so
# modules can come and go without any web-server config changes.
#
# Responses are streamed (requests stream=True + a generator Response) so
# long-lived MJPEG streams work; Flask's dev server is threaded by default,
# so an open stream does not block ordinary API calls.

_HOP_BY_HOP_HEADERS = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailer", "transfer-encoding", "upgrade", "host", "content-length",
}


def _copy_tcp_port(module: str, cid: str, socket_name: str) -> int | None:
    """Allocated TCP port of one program copy's socket, or None."""
    entry = load_registry().get("modules", {}).get(module)
    if entry is None:
        return None
    for prog_copies in (entry.get("copies") or {}).values():
        copy = (prog_copies or {}).get(cid)
        if copy is None:
            continue
        for s in (copy or {}).get("sockets", []):
            if isinstance(s, dict) and s.get("name") == socket_name and s.get("type") == "tcp":
                port = s.get("port")
                return port if isinstance(port, int) else None
    return None


def _module_tcp_port(module: str, socket_name: str) -> int | None:
    """Allocated TCP port of an installed module's socket, or None.

    Resolves the module-level (base program) port; copies of copyable
    programs are proxied per copy — see /proxy/<module>/copy/<cid>/<socket>/...
    """
    entry = load_registry().get("modules", {}).get(module)
    if entry is None:
        return None
    for s in entry.get("manifest", {}).get("sockets", []):
        if s.get("name") == socket_name and s.get("type") == "tcp":
            port = s.get("port")
            return port if isinstance(port, int) else None
    return None


def _proxy_options_response():
    resp = app.make_default_options_response()
    resp.headers["Access-Control-Allow-Origin"]  = _ALLOWED_ORIGIN
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, PATCH, DELETE, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return resp


def _proxy_to_port(port: int, rest: str, desc: str):
    """Forward the current request to 127.0.0.1:<port>/<rest> (streamed)."""
    url = f"http://127.0.0.1:{port}/{rest}"
    if request.query_string:
        url += "?" + request.query_string.decode()
    headers = {
        k: v for k, v in request.headers.items()
        if k.lower() not in _HOP_BY_HOP_HEADERS
    }
    try:
        upstream = _http.request(
            request.method,
            url,
            headers=headers,
            data=request.get_data(),
            stream=True,
            # Connect deadline only — no read deadline, or MJPEG streams die.
            timeout=(5, None),
        )
    except _http.exceptions.ConnectionError:
        return jsonify({
            "error": f"{desc} is unreachable on port {port}"
        }), 502
    except _http.exceptions.RequestException as exc:
        return jsonify({"error": f"proxy error: {exc}"}), 502

    resp_headers = {
        k: v for k, v in upstream.headers.items()
        if k.lower() not in _HOP_BY_HOP_HEADERS
    }
    return Response(
        upstream.iter_content(chunk_size=64 * 1024),
        status=upstream.status_code,
        headers=resp_headers,
    )


@app.route("/proxy/<module>/<socket_name>/", defaults={"rest": ""},
           methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
@app.route("/proxy/<module>/<socket_name>/<path:rest>",
           methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
def module_socket_proxy(module, socket_name, rest):
    port = _module_tcp_port(module, socket_name)
    if port is None:
        return jsonify({
            "error": f"no such module tcp socket: {module}/{socket_name}"
        }), 404

    if request.method == "OPTIONS":
        return _proxy_options_response()
    return _proxy_to_port(port, rest, f"{module}/{socket_name}")


@app.route("/proxy/<module>/copy/<cid>/<socket_name>/", defaults={"rest": ""},
           methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
@app.route("/proxy/<module>/copy/<cid>/<socket_name>/<path:rest>",
           methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
def module_copy_socket_proxy(module, cid, socket_name, rest):
    port = _copy_tcp_port(module, cid, socket_name)
    if port is None:
        return jsonify({
            "error": f"no such program copy tcp socket: {module}/{cid}/{socket_name}"
        }), 404

    if request.method == "OPTIONS":
        return _proxy_options_response()
    return _proxy_to_port(port, rest, f"{module}/{cid}/{socket_name}")

# ── Global recording trigger ───────────────────────────────────────────────────
# Headless fan-out to every installed module's `recording`-type UI component —
# the server-side counterpart of the dashboard's master-record widget, which
# used to do this as N independent fetch() PUTs from browser JS (see
# dashboard.html buildRecordingRow()/WIDGET_RENDERERS['master-record']) and so
# only ever ran while a tab was open. This lives here (rather than in a
# module) because it needs load_registry()/port-resolution access. The
# eventide-core module's scheduler program calls this over loopback when a
# cron job fires.

def _recording_components() -> list[dict]:
    """Server-side mirror of the frontend's collectUiComponents() (see
    dashboard.html), filtered to type == "recording": every installed
    module's recording component, expanded once per program copy that binds
    the component's socket (docs/MODULES.md "Program copies")."""
    out = []
    registry = load_registry()
    for name, entry in registry.get("modules", {}).items():
        m = entry.get("manifest", {})
        copies_by_prog = entry.get("copies") or {}
        # socket name -> copy ids whose program-copy binds it
        copy_ids_by_socket: dict[str, set] = {}
        for prog_copies in copies_by_prog.values():
            for copy in (prog_copies or {}).values():
                for s in (copy or {}).get("sockets", []):
                    if isinstance(s, dict) and s.get("name"):
                        copy_ids_by_socket.setdefault(s["name"], set()).add(copy.get("id"))
        for c in m.get("ui", []):
            if not isinstance(c, dict) or c.get("type") != "recording":
                continue
            sock = c.get("socket")
            if not sock or not c.get("put"):
                continue
            out.append({"mod": name, "copy": None, **c})
            for cid in sorted(copy_ids_by_socket.get(sock, ())):
                out.append({"mod": name, "copy": cid, **c})
    return out


def _trigger_recording(want: bool, duration: float | None = None) -> list[dict]:
    """PUT {"<key>": want} to every recording component from
    _recording_components(). When starting with a duration, schedules a stop
    fan-out after `duration` seconds — a server-side replacement for
    buildRecordingRow's client-side scheduleAutoStop() setTimeout, so it
    still fires with no browser open. Returns a per-source result list."""
    results = []
    for comp in _recording_components():
        key = comp.get("key") or "recording"
        port = (_copy_tcp_port(comp["mod"], comp["copy"], comp["socket"])
                if comp.get("copy") else _module_tcp_port(comp["mod"], comp["socket"]))
        entry = {"mod": comp["mod"], "copy": comp.get("copy")}
        if port is None:
            entry.update(ok=False, error="offline")
            results.append(entry)
            continue
        body = {key: want}
        if want and duration:
            dur_key = (comp.get("duration") or {}).get("key") or "duration_seconds"
            body[dur_key] = duration
        try:
            r = _http.put(f"http://127.0.0.1:{port}{comp['put']}", json=body, timeout=5)
            entry.update(ok=r.ok, status=r.status_code)
        except _http.exceptions.RequestException as exc:
            entry.update(ok=False, error=str(exc))
        results.append(entry)

    if want and duration:
        threading.Timer(duration, _trigger_recording, kwargs={"want": False}).start()
    return results


@app.route("/api/recording/trigger", methods=["POST"])
def api_recording_trigger():
    data = request.get_json(silent=True) or {}
    want = bool(data.get("recording", True))
    duration = data.get("duration_seconds")
    duration = float(duration) if isinstance(duration, (int, float)) and duration > 0 else None
    results = _trigger_recording(want, duration)
    return jsonify({"ok": True, "count": len(results), "results": results})


# ── Viewfinder API ────────────────────────────────────────────────────────────

@app.route("/api/viewfinder/<mode>/start", methods=["POST"])
def api_vf_start(mode):
    if mode not in ("live", "replay"):
        abort(400)
    data = request.get_json() or {}
    params = {
        "fps":     int(data.get("fps",     vf_configs[mode]["fps"])),
        "quality": int(data.get("quality", vf_configs[mode]["quality"])),
        "width":   int(data.get("width",   vf_configs[mode]["width"])),
        "height":  int(data.get("height",  vf_configs[mode]["height"])),
    }
    with proc_lock:
        kill_proc(viewfinders[mode])
        proc, err = start_viewfinder(mode, params)
        if err:
            return jsonify({"error": err}), 500
        viewfinders[mode] = proc
        vf_configs[mode]  = params
    return jsonify({"ok": True, "params": params})


@app.route("/api/viewfinder/<mode>/stop", methods=["POST"])
def api_vf_stop(mode):
    if mode not in ("live", "replay"):
        abort(400)
    with proc_lock:
        kill_proc(viewfinders[mode])
        viewfinders[mode] = None
    return jsonify({"ok": True})


@app.route("/api/viewfinder/<mode>/status")
def api_vf_status(mode):
    if mode not in ("live", "replay"):
        abort(400)
    with proc_lock:
        proc    = viewfinders[mode]
        running = proc is not None and proc.poll() is None
    return jsonify({"running": running, "params": vf_configs[mode]})

# ── Per-camera stream config ──────────────────────────────────────────────────

@app.route("/api/stream/<cam>/config", methods=["POST"])
def api_stream_config(cam):
    """Apply JPEG quality / resolution settings for a live stream camera."""
    if cam not in stream_configs:
        abort(400)
    data = request.get_json() or {}
    cfg_update = {
        "quality": int(data.get("quality", stream_configs[cam]["quality"])),
        "width":   int(data.get("width",   stream_configs[cam]["width"])),
        "height":  int(data.get("height",  stream_configs[cam]["height"])),
    }
    stream_configs[cam].update(cfg_update)
    # Hook: if you have a socket/IPC interface to the camera processes, send
    # the new settings here.  For now we just persist and acknowledge.
    return jsonify({"ok": True, "cam": cam, "params": stream_configs[cam]})


@app.route("/api/stream/<cam>/config")
def api_stream_config_get(cam):
    if cam not in stream_configs:
        abort(400)
    return jsonify(stream_configs[cam])

# ── System settings ───────────────────────────────────────────────────────────
# The SETTINGS tab reads/writes a small persisted JSON blob. Unknown keys are
# accepted so the UI can evolve without backend changes; type coercion is left
# to the UI for now.

@app.route("/api/settings")
def api_settings_get():
    global _settings
    with _settings_lock:
        _settings = load_settings()
        resp = dict(_settings)
    # Live-computed, not persisted: lets the dashboard show a health badge
    # for the recordings directory (e.g. "card removed") without the user
    # needing to touch the setting again to find out it's broken.
    rd = current_recordings_dir()
    resp["recordings_dir_effective"] = rd
    resp["recordings_dir_exists"] = Path(rd).is_dir()
    resp["recordings_dir_is_mount"] = os.path.ismount(rd) if resp["recordings_dir_exists"] else False
    if resp["recordings_dir_exists"]:
        try:
            usage = shutil.disk_usage(rd)
            resp["recordings_dir_free_bytes"] = usage.free
            resp["recordings_dir_free_pct"] = round(usage.free / usage.total * 100, 1) if usage.total else 0
        except OSError:
            resp["recordings_dir_free_bytes"] = None
            resp["recordings_dir_free_pct"] = None
    else:
        resp["recordings_dir_free_bytes"] = None
        resp["recordings_dir_free_pct"] = None
    warn_pct = resp.get("low_disk_warn_pct")
    resp["recordings_dir_low_disk"] = (
        resp["recordings_dir_free_pct"] is not None
        and isinstance(warn_pct, (int, float))
        and resp["recordings_dir_free_pct"] < warn_pct
    )
    resp["hostname"] = current_hostname()
    resp["timezone"] = current_timezone()
    return jsonify(resp)


@app.route("/api/settings", methods=["POST"])
def api_settings_post():
    global _settings
    data = request.get_json() or {}
    if not isinstance(data, dict):
        return jsonify({"error": "settings body must be a JSON object"}), 400

    # hostname/timezone are OS state, not persisted settings.json values —
    # pulled out of data before the generic merge below (see current_
    # hostname()/current_timezone()) and applied directly via systemd tools.
    # Only the validated /api/camera-profile route may write this: it holds
    # endpoints the backend later calls on its own.
    data.pop("camera_profile", None)

    new_hostname = data.pop("hostname", None)
    if new_hostname is not None:
        err = _validate_hostname(new_hostname)
        if err:
            return jsonify({"error": err}), 400

    new_timezone = data.pop("timezone", None)
    if new_timezone is not None:
        err = _validate_timezone(new_timezone)
        if err:
            return jsonify({"error": err}), 400

    if "recordings_dir" in data:
        err = _validate_recordings_dir(data["recordings_dir"])
        if err:
            return jsonify({"error": err}), 400

    if "retention_days" in data and data["retention_days"] is not None:
        days = data["retention_days"]
        if not isinstance(days, (int, float)) or isinstance(days, bool) or days <= 0:
            return jsonify({"error": "retention_days must be a positive number, or null to disable"}), 400

    for key in ("watchdog_wait_secs", "watchdog_cycle_secs", "watchdog_recovery_secs"):
        if key in data:
            val = data[key]
            if not isinstance(val, (int, float)) or isinstance(val, bool) or val <= 0:
                return jsonify({"error": f"{key} must be a positive number"}), 400

    if "kiosk_duration_secs" in data:
        val = data["kiosk_duration_secs"]
        if not isinstance(val, (int, float)) or isinstance(val, bool) or val < 0 or val > 3600:
            return jsonify({"error": "kiosk_duration_secs must be a number between 0 and 3600"}), 400

    if "kiosk_main_cam" in data and not isinstance(data["kiosk_main_cam"], str):
        return jsonify({"error": "kiosk_main_cam must be a string"}), 400

    warnings: list[str] = []
    if new_hostname is not None and new_hostname != current_hostname():
        ok, msg = _set_hostname(new_hostname)
        if not ok:
            return jsonify({"error": msg}), 500
        if msg:
            warnings.append(msg)

    if new_timezone is not None and new_timezone != current_timezone():
        ok, msg = _set_timezone(new_timezone)
        if not ok:
            return jsonify({"error": msg}), 500
        if msg:
            warnings.append(msg)

    with _settings_lock:
        _settings = load_settings()
        old_dir = current_recordings_dir()
        _settings.update(data)
        save_settings(_settings)

        redirected: list[str] = []
        if "recordings_dir" in data and data["recordings_dir"] != old_dir:
            try:
                redirected = _redirect_modules_to(data["recordings_dir"])
            except OSError as exc:
                resp = dict(_settings)
                resp["error"] = f"settings saved, but failed to redirect modules: {exc}"
                return jsonify(resp), 500

        changed_wd_keys = _WATCHDOG_KEYS.intersection(data)
        if changed_wd_keys:
            wd_warning = _push_watchdog_config_to_mcu(changed_wd_keys)
            if wd_warning:
                warnings.append(wd_warning)

        resp = dict(_settings)
        resp["_modules_redirected"] = redirected
        resp["hostname"] = current_hostname()
        resp["timezone"] = current_timezone()
        if warnings:
            resp["_warnings"] = warnings
        return jsonify(resp)


# ── Hardware watchdog (I2C) ─────────────────────────────────────────────────────
# The watchdog board is a CH32V003 MCU acting as an I2C slave (address 0x67,
# register map shared with code/watchdog.py and the MCU firmware's main.c —
# keep all three in sync). watchdog.py only touches I2C once at its own
# startup (arm + set timeout) then spends the rest of its life toggling a
# GPIO feed pin, so occasional reads/writes from this process don't meaningfully
# contend with it. The MCU has no flash/EEPROM: it forgets everything on a
# real power loss, so _push_watchdog_config_to_mcu() re-applies the Pi's saved
# settings every time this backend starts (see main()), not just when the
# user changes them from the dashboard.

_WATCHDOG_I2C_ADDR = 0x67
_WATCHDOG_REG_ON_OFF        = 0x01
_WATCHDOG_REG_TIME          = 0x02
_WATCHDOG_REG_STATE         = 0x04
_WATCHDOG_REG_FW_VERSION    = 0x05
_WATCHDOG_REG_CYCLE_TIME    = 0x06
_WATCHDOG_REG_RECOVERY_TIME = 0x07
_WATCHDOG_VAL_ON  = 0x03
_WATCHDOG_VAL_OFF = 0x02
_WATCHDOG_FW_VERSION = 0x01

# i2c_bus per board — mirrors code/watchdog.py's BOARDS dict (that file is the
# hardware-verified source of truth; only the bus number is duplicated here,
# not the GPIO feed-pin wiring this process has no reason to touch).
_WATCHDOG_I2C_BUS_BY_BOARD = {"raspbian": 1, "orangepi": 2, "cubie": 7}

_WATCHDOG_KEYS = frozenset((
    "watchdog_enabled", "watchdog_wait_secs", "watchdog_cycle_secs", "watchdog_recovery_secs",
))


_WATCHDOG_UNIT_PATHS = (
    "/etc/systemd/system/watchdog.service",
    "/lib/systemd/system/watchdog.service",
)


def _watchdog_board() -> str | None:
    """Which BOARDS entry this device is. EVENTIDE_BOARD is only stamped into
    watchdog.service's environment by install.sh (see install_watchdog_service),
    not eventide.service's — so if it isn't set here, read it back out of that
    unit file rather than guessing the board (a wrong guess means talking to
    the wrong I2C bus)."""
    board = os.environ.get("EVENTIDE_BOARD")
    if board:
        return board
    for unit in _WATCHDOG_UNIT_PATHS:
        try:
            text = Path(unit).read_text()
        except OSError:
            continue
        m = re.search(r"^\s*Environment=EVENTIDE_BOARD=(\S+)\s*$", text, re.MULTILINE)
        if m:
            return m.group(1)
    return None


def _watchdog_i2c_bus():
    """The smbus2.SMBus for this board, or raises RuntimeError/OSError with a
    clear reason. Opened fresh per call — this is a low-frequency control
    path (settings changes + once at startup), not worth holding a handle."""
    board = _watchdog_board()
    if not board or board not in _WATCHDOG_I2C_BUS_BY_BOARD:
        raise RuntimeError(f"no I2C bus known for EVENTIDE_BOARD={board!r}")
    try:
        import smbus2
    except ImportError as exc:
        raise RuntimeError("smbus2 not installed") from exc
    return smbus2.SMBus(_WATCHDOG_I2C_BUS_BY_BOARD[board])


def _watchdog_i2c_write(reg: int, value: int, width: int = 1) -> None:
    bus = _watchdog_i2c_bus()
    try:
        if width == 1:
            bus.write_i2c_block_data(_WATCHDOG_I2C_ADDR, reg, [value & 0xFF])
        else:
            bus.write_i2c_block_data(_WATCHDOG_I2C_ADDR, reg, [value & 0xFF, (value >> 8) & 0xFF])
    finally:
        bus.close()


def _watchdog_i2c_read(reg: int, width: int = 1) -> int:
    bus = _watchdog_i2c_bus()
    try:
        data = bus.read_i2c_block_data(_WATCHDOG_I2C_ADDR, reg, width)
        return data[0] if width == 1 else data[0] + (data[1] << 8)
    finally:
        bus.close()


def _watchdog_mcu_reachable() -> bool:
    try:
        return _watchdog_i2c_read(_WATCHDOG_REG_FW_VERSION) == _WATCHDOG_FW_VERSION
    except (RuntimeError, OSError):
        return False


def _push_watchdog_config_to_mcu(keys=None) -> str | None:
    """Write the given (default: all) watchdog_* settings to the MCU over
    I2C. Returns None on success, or a warning string if the MCU couldn't be
    reached — the setting stays persisted in settings.json regardless and
    takes effect next time the MCU is reachable."""
    keys = keys or _WATCHDOG_KEYS
    try:
        if "watchdog_enabled" in keys:
            _watchdog_i2c_write(_WATCHDOG_REG_ON_OFF,
                                 _WATCHDOG_VAL_ON if _settings["watchdog_enabled"] else _WATCHDOG_VAL_OFF)
        if "watchdog_wait_secs" in keys:
            _watchdog_i2c_write(_WATCHDOG_REG_TIME, int(_settings["watchdog_wait_secs"]), width=2)
        if "watchdog_cycle_secs" in keys:
            _watchdog_i2c_write(_WATCHDOG_REG_CYCLE_TIME, int(_settings["watchdog_cycle_secs"]), width=2)
        if "watchdog_recovery_secs" in keys:
            _watchdog_i2c_write(_WATCHDOG_REG_RECOVERY_TIME, int(_settings["watchdog_recovery_secs"]), width=2)
        return None
    except (RuntimeError, OSError) as exc:
        return f"could not reach watchdog MCU over I2C: {exc}"


# Read-only: reports live MCU reachability alongside the persisted settings.
# Setting changes themselves go through the generic POST /api/settings (see
# the watchdog validation block + _push_watchdog_config_to_mcu call there) —
# the watchdog fields need no special-cased apply route, only this extra
# read for the SETTINGS tab's status badge.
@app.route("/api/watchdog/config")
def api_watchdog_config_get():
    resp = {k: _settings.get(k, DEFAULT_SETTINGS[k]) for k in _WATCHDOG_KEYS}
    resp["mcu_reachable"] = _watchdog_mcu_reachable()
    return jsonify(resp)


# ── Camera profile ────────────────────────────────────────────────────────────
# The camera modules (EVK, Basler, motorized lens) keep settings changed at
# runtime — biases, exposure, zoom, ... — only in memory, so a restart or
# reboot puts them back to their CLI defaults. The kiosk reports every change
# here; it's saved in settings.json and camera_profile_loop() re-applies it
# whenever a module's settings API comes (back) up. That's once per
# down->up transition, not continuously, so a value changed afterwards from
# somewhere else (the dashboard, say) isn't fought over until the next restart.
# The kiosk supplies each module's endpoint (it already discovers them from
# the manifests), which is stored with the values; the module's port is still
# resolved from the registry at apply time.
#
# PROVISIONAL — this is a stopgap, not the intended design, and is due to be
# rewritten. Known gaps: only the kiosk writes the profile (dashboard changes
# aren't saved), the saved values silently win over a module's startup args at
# every start, and there's no way to view or clear it in the UI. The likely
# direction is for each module to declare which of its settings persist, and
# their defaults, in its eventide-module.json, with the platform owning the
# storage and re-apply. Don't build further on this shape until that's decided.

_CAM_ID_RE = re.compile(r"^[a-z0-9_]{1,30}$")
_CAM_KEY_RE = re.compile(r"^[A-Za-z0-9_]{1,40}$")
_CAM_PATH_RE = re.compile(r"^/[\w./-]{0,199}$")
_CAM_PROFILE_POLL_S = 5
_CAM_PROFILE_APPLY_TRIES = 12   # a camera can answer its API before it's ready to take settings
_CAM_PROFILE_DOWN_AFTER = 3     # consecutive failed probes before "down" — a busy module mustn't flap


@app.route("/api/camera-profile")
def api_camera_profile_get():
    return jsonify((_settings or {}).get("camera_profile") or {})


@app.route("/api/camera-profile", methods=["POST"])
def api_camera_profile_post():
    global _settings
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "body must be a JSON object"}), 400
    cam, target, values = data.get("cam"), data.get("target"), data.get("values")
    if not isinstance(cam, str) or not _CAM_ID_RE.match(cam):
        return jsonify({"error": "cam must be a short lowercase identifier"}), 400
    if not isinstance(target, dict):
        return jsonify({"error": "target must be an object"}), 400
    module, sock = target.get("module"), target.get("socket")
    get_path, put_path, method = target.get("get"), target.get("put"), target.get("method")
    if not (isinstance(module, str) and isinstance(sock, str) and 0 < len(module) <= 100 and 0 < len(sock) <= 100):
        return jsonify({"error": "target.module and target.socket must be non-empty strings"}), 400
    if not (isinstance(get_path, str) and _CAM_PATH_RE.match(get_path)
            and isinstance(put_path, str) and _CAM_PATH_RE.match(put_path)):
        return jsonify({"error": "target.get and target.put must be plain URL paths"}), 400
    if method not in ("POST", "PUT", "PATCH"):
        return jsonify({"error": "target.method must be POST, PUT or PATCH"}), 400
    if _module_tcp_port(module, sock) is None:
        return jsonify({"error": f"no such module tcp socket: {module}/{sock}"}), 400
    if not isinstance(values, dict) or not values or len(values) > 30:
        return jsonify({"error": "values must be a non-empty object"}), 400
    for k, v in values.items():
        ok_type = isinstance(v, (bool, str)) and (not isinstance(v, str) or len(v) <= 64) \
            or (isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float("inf"))
        if not _CAM_KEY_RE.match(str(k)) or not ok_type:
            return jsonify({"error": f"invalid value for {k!r}"}), 400

    with _settings_lock:
        _settings = load_settings()
        profile = dict(_settings.get("camera_profile") or {})
        if cam not in profile and len(profile) >= 20:
            return jsonify({"error": "too many cameras in the profile"}), 400
        merged = dict((profile.get(cam) or {}).get("values") or {})
        merged.update(values)
        profile[cam] = {
            "target": {"module": module, "socket": sock, "get": get_path, "put": put_path, "method": method},
            "values": merged,
        }
        _settings["camera_profile"] = profile
        save_settings(_settings)
        return jsonify(profile[cam])


def _camera_profile_apply(entry: dict) -> bool:
    """PUT/POST each saved value to its module, one key per request (the same
    shape the kiosk itself sends). True only if every one was accepted."""
    t = entry["target"]
    port = _module_tcp_port(t["module"], t["socket"])
    if port is None:
        return False
    url = f"http://127.0.0.1:{port}{t['put']}"
    # "mode" first: a lens's zoom/focus only mean something once its focus mode is set.
    ok = True
    for key in sorted(entry["values"], key=lambda k: (k != "mode", k)):
        try:
            r = _http.request(t["method"], url, json={key: entry["values"][key]}, timeout=5)
            if not r.ok:
                ok = False
        except _http.exceptions.RequestException:
            ok = False
    return ok


def camera_profile_loop() -> None:
    reachable: dict = {}   # cam -> settings API answered on the last check that counted
    fails: dict = {}       # cam -> consecutive failed probes
    pending: dict = {}     # cam -> apply attempts left
    while True:
        time.sleep(_CAM_PROFILE_POLL_S)
        # Snapshot: the API handlers replace the profile from other threads.
        profile = json.loads(json.dumps((_settings or {}).get("camera_profile") or {}))
        for cam, entry in profile.items():
            try:
                t = entry["target"]
                port = _module_tcp_port(t["module"], t["socket"])
                up = False
                if port is not None:
                    try:
                        up = _http.get(f"http://127.0.0.1:{port}{t['get']}", timeout=3).ok
                    except _http.exceptions.RequestException:
                        up = False
                if up:
                    fails[cam] = 0
                    if not reachable.get(cam):
                        reachable[cam] = True
                        pending[cam] = _CAM_PROFILE_APPLY_TRIES
                else:
                    fails[cam] = fails.get(cam, 0) + 1
                    if fails[cam] >= _CAM_PROFILE_DOWN_AFTER:
                        reachable[cam] = False
                        pending.pop(cam, None)
                if pending.get(cam):
                    if _camera_profile_apply(entry):
                        print(f"[camera-profile] restored {cam}: {', '.join(entry['values'])}", flush=True)
                        pending.pop(cam)
                    else:
                        pending[cam] -= 1
                        if pending[cam] <= 0:
                            print(f"[camera-profile] gave up restoring {cam} (module kept rejecting the settings)", flush=True)
                            pending.pop(cam)
            except Exception as exc:  # one bad entry must not stop the rest, or the thread
                print(f"[camera-profile] error handling {cam}: {exc}", flush=True)


# ── Tailscale ─────────────────────────────────────────────────────────────────
# install.sh installs and enables tailscaled but deliberately never runs
# `tailscale up` — connecting is entirely a SETTINGS-tab action here, since no
# auth key exists at install time. The auth key is only ever used once (in
# api_tailscale_connect) and never persisted anywhere by this process —
# tailscaled's own state under /var/lib/tailscale is what survives reboots,
# the same way the SSH deploy key flow never re-derives its key from
# settings.json.

def _tailscale_status() -> dict:
    if not shutil.which("tailscale"):
        return {"installed": False, "connected": False, "state": None, "ip": None, "hostname": None}
    try:
        proc = subprocess.run(
            ["tailscale", "status", "--json"],
            capture_output=True, text=True, timeout=10,
        )
        data = json.loads(proc.stdout) if proc.stdout else {}
    except (subprocess.TimeoutExpired, OSError, json.JSONDecodeError):
        return {"installed": True, "connected": False, "state": None, "ip": None, "hostname": None}

    # BackendState is the authoritative signal ("Running", "Stopped",
    # "NeedsLogin", "Starting", ...). Don't infer it from Self/TailscaleIPs: a
    # stopped or logged-out node keeps reporting its last-known IPs, which
    # made a disconnected device look connected.
    state = data.get("BackendState")
    connected = state == "Running"
    self_info = data.get("Self") or {}
    ips = self_info.get("TailscaleIPs") or []
    return {
        "installed": True,
        "connected": connected,
        "state": state,
        "ip": ips[0] if connected and ips else None,
        "hostname": (self_info.get("DNSName", "").rstrip(".") or None) if connected else None,
    }


@app.route("/api/tailscale/status")
def api_tailscale_status():
    return jsonify(_tailscale_status())


@app.route("/api/tailscale/connect", methods=["POST"])
def api_tailscale_connect():
    if not shutil.which("tailscale"):
        return jsonify({"error": "tailscale is not installed on this device"}), 500
    data = request.get_json(silent=True) or {}
    authkey = data.get("authkey")
    if not isinstance(authkey, str) or not authkey.strip():
        return jsonify({"error": "authkey must be a non-empty string"}), 400
    # Also used to re-point an already-configured device at a different key/
    # tailnet, so both flags matter: without --force-reauth an already-logged-
    # in node silently ignores the new key, and without --reset `up` refuses
    # to run whenever earlier flags (e.g. --hostname) differ from defaults and
    # aren't all restated. The dashboard owns this config, so resetting
    # anything set by hand via the CLI is the intended trade.
    try:
        proc = subprocess.run(
            ["tailscale", "up", f"--authkey={authkey.strip()}", f"--hostname={current_hostname()}",
             "--reset", "--force-reauth"],
            capture_output=True, text=True, timeout=30,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        return jsonify({"error": f"tailscale up failed: {exc}"}), 500
    if proc.returncode != 0:
        return jsonify({"error": f"tailscale up failed: {proc.stderr.strip() or proc.stdout.strip()}"}), 500
    return jsonify(_tailscale_status())


@app.route("/api/tailscale/disconnect", methods=["POST"])
def api_tailscale_disconnect():
    if not shutil.which("tailscale"):
        return jsonify({"error": "tailscale is not installed on this device"}), 500
    try:
        proc = subprocess.run(["tailscale", "down"], capture_output=True, text=True, timeout=15)
    except (subprocess.TimeoutExpired, OSError) as exc:
        return jsonify({"error": f"tailscale down failed: {exc}"}), 500
    if proc.returncode != 0:
        return jsonify({"error": f"tailscale down failed: {proc.stderr.strip() or proc.stdout.strip()}"}), 500
    return jsonify(_tailscale_status())


# ── System power ──────────────────────────────────────────────────────────────
# Both eventide.service and watchdog.service already run as root (see
# config/eventide.service), so no sudo/password handling is needed here.
# systemctl poweroff/reboot signal systemd and return immediately — the actual
# shutdown sequence runs asynchronously — so a plain subprocess.run + jsonify
# response is enough; no threading required to answer the HTTP request first.
# The dashboard is responsible for the "type SHUTDOWN/REBOOT to confirm" gate;
# these routes trust whatever calls them.

@app.route("/api/system/shutdown", methods=["POST"])
def api_system_shutdown():
    try:
        subprocess.run(["systemctl", "poweroff"], check=True, capture_output=True, text=True, timeout=10)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
        return jsonify({"error": f"shutdown failed: {exc}"}), 500
    return jsonify({"ok": True})


@app.route("/api/system/reboot", methods=["POST"])
def api_system_reboot():
    try:
        subprocess.run(["systemctl", "reboot"], check=True, capture_output=True, text=True, timeout=10)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
        return jsonify({"error": f"reboot failed: {exc}"}), 500
    return jsonify({"ok": True})


# ── Recordings ────────────────────────────────────────────────────────────────
# Recording sources are module-driven: every installed module that declares
# `recordings_subdir` in its manifest gets a recordings directory
# (<recordings_dir>/<recordings_subdir>) and shows up as a source here.
# Copies of copyable programs record to their own directory
# (<recordings_subdir>-<cid>) and appear as their own sources.  The
# dashboard's PLAYBACK tab builds one inner tab per source — sources no
# installed module declares simply do not exist.

def _recording_sources() -> list[dict]:
    """Recording sources declared by installed modules: [{name, module}]."""
    sources = []
    for mod_name, entry in load_registry().get("modules", {}).items():
        manifest = entry.get("manifest", {})
        sub = manifest.get("recordings_subdir")
        if isinstance(sub, str) and sub:
            sources.append({"name": sub, "module": mod_name})
        for p in manifest.get("programs", []):
            if not isinstance(p, dict) or "name" not in p:
                continue
            for cid in ((entry.get("copies") or {}).get(p["name"])) or {}:
                csub = _copy_recordings_subdir(manifest, p, cid)
                if csub:
                    sources.append({
                        "name": csub,
                        "module": f"{mod_name} ({p['name']}/{cid})",
                    })
    sources.sort(key=lambda s: s["name"])
    return sources


def _recordings_dir(source: str) -> Path:
    return Path(current_recordings_dir()) / source


def _favorites_path(source: str) -> Path:
    return _recordings_dir(source) / ".favorites.json"


def _load_favorites(source: str) -> set[str]:
    path = _favorites_path(source)
    if not path.exists():
        return set()
    try:
        data = json.loads(path.read_text())
        if isinstance(data, list):
            return {str(x) for x in data if isinstance(x, str)}
    except (json.JSONDecodeError, OSError):
        pass
    return set()


def _save_favorites(source: str, favorites: set[str]) -> None:
    path = _favorites_path(source)
    _atomic_write(path, json.dumps(sorted(favorites), indent=2) + "\n")


@app.route("/api/recordings")
def list_recording_sources():
    """List the recording sources declared by installed modules."""
    return jsonify({"sources": _recording_sources()})


@app.route("/api/recordings/<source>")
def list_recordings_source(source):
    if source not in {s["name"] for s in _recording_sources()}:
        return jsonify({"error": f"unknown recording source: {source}"}), 404
    return _list_recordings_for(source)


RECORDING_EXTENSIONS = ("*.raw", "*.mp4", "*.h264", "*.jsonl", "*.basler")

def _scan_recordings(source: str) -> list[dict]:
    """Every recording file for `source`: {name, size, ext, favorited,
    mtime, pending}. Shared by the file-list endpoint and retention
    (preview + sweep) below, so both agree on exactly what counts as a
    recording."""
    recordings_dir = _recordings_dir(source)
    if not recordings_dir.exists():
        return []
    favorites = _load_favorites(source)
    seen = set()
    entries = []
    for pattern in RECORDING_EXTENSIONS:
        for f in recordings_dir.glob(pattern):
            if f.is_file() and f.name not in seen:
                seen.add(f.name)
                st = f.stat()
                entries.append({
                    "name": f.name,
                    "size": st.st_size,
                    "ext": f.suffix.lstrip("."),
                    "favorited": f.name in favorites,
                    "mtime": st.st_mtime,
                    "pending": False,
                })
    # Recordings still being staged/copied into place (e.g. a module that
    # writes to a fast local cache first and migrates to the true
    # recordings directory afterward, like basler-camera's tmp-recordings
    # feature) show up here as "<final-name>.part" while the copy is in
    # progress. Surface them so the browser shows the file exists and is
    # still being saved, rather than a gap until the copy completes — name
    # is the eventual real name (the .part suffix stripped), not the
    # literal in-progress filename on disk.
    for f in recordings_dir.glob("*.part"):
        if not f.is_file():
            continue
        final_name = f.name[: -len(".part")]
        if final_name in seen:
            continue
        seen.add(final_name)
        st = f.stat()
        entries.append({
            "name": final_name,
            "size": st.st_size,
            "ext": Path(final_name).suffix.lstrip("."),
            "favorited": False,
            "mtime": st.st_mtime,
            "pending": True,
        })
    return entries


def _list_recordings_for(source: str):
    entries = _scan_recordings(source)
    # Favorites first, then newest-by-name descending.
    entries.sort(key=lambda x: (-int(x["favorited"]), x["name"]), reverse=False)
    return jsonify({"files": entries})


@app.route("/api/recordings/<source>/<filename>/download")
def download_recording(source, filename):
    if source not in {s["name"] for s in _recording_sources()}:
        return jsonify({"error": f"unknown recording source: {source}"}), 404
    recordings_dir = _recordings_dir(source)
    filepath = (recordings_dir / filename).resolve()
    if filepath.parent != recordings_dir.resolve():
        abort(400)
    if not filepath.exists():
        abort(404)
    return send_file(filepath, as_attachment=True, download_name=filename)


@app.route("/api/recordings/<source>/<filename>/favorite", methods=["POST"])
def favorite_recording(source, filename):
    if source not in {s["name"] for s in _recording_sources()}:
        return jsonify({"error": f"unknown recording source: {source}"}), 404
    recordings_dir = _recordings_dir(source)
    filepath = (recordings_dir / filename).resolve()
    if filepath.parent != recordings_dir.resolve():
        return jsonify({"error": "invalid filename"}), 400
    if not filepath.exists():
        return jsonify({"error": "file not found"}), 404
    favorites = _load_favorites(source)
    if filename in favorites:
        favorites.discard(filename)
        favorited = False
    else:
        favorites.add(filename)
        favorited = True
    _save_favorites(source, favorites)
    return jsonify({"favorited": favorited, "favorites": sorted(favorites)})


@app.route("/api/recordings/<source>/<filename>", methods=["DELETE"])
def delete_recording(source, filename):
    if source not in {s["name"] for s in _recording_sources()}:
        return jsonify({"error": f"unknown recording source: {source}"}), 404
    recordings_dir = _recordings_dir(source)
    filepath = (recordings_dir / filename).resolve()
    if filepath.parent != recordings_dir.resolve():
        return jsonify({"error": "invalid filename"}), 400
    if not filepath.exists():
        return jsonify({"error": "file not found"}), 404
    try:
        filepath.unlink()
        favorites = _load_favorites(source)
        if filename in favorites:
            favorites.discard(filename)
            _save_favorites(source, favorites)
        return jsonify({"ok": True})
    except OSError as exc:
        return jsonify({"error": f"delete failed: {exc}"}), 500


# ── Retention ────────────────────────────────────────────────────────────────
# Age-based pruning of old recordings. retention_days (the cutoff) and
# retention_enabled (the actual-deletion opt-in) are separate settings on
# purpose: /api/retention/preview always works off retention_days alone, so
# the dashboard can show exactly what a cutoff would delete before the user
# ever turns automatic deletion on. Favorited recordings are never touched.

def _retention_candidates(days: float) -> list[dict]:
    cutoff = time.time() - days * 86400
    candidates = []
    for source in _recording_sources():
        for f in _scan_recordings(source["name"]):
            # Never sweep a recording that's still being written/copied
            # into place — it isn't really "here" yet under that name.
            if not f["favorited"] and not f["pending"] and f["mtime"] < cutoff:
                candidates.append({
                    "source": source["name"],
                    "name": f["name"],
                    "size": f["size"],
                    "age_days": round((time.time() - f["mtime"]) / 86400, 1),
                })
    candidates.sort(key=lambda x: x["age_days"], reverse=True)
    return candidates


@app.route("/api/retention/preview")
def api_retention_preview():
    days = request.args.get("days", type=float)
    if days is None:
        days = _settings.get("retention_days")
    if not isinstance(days, (int, float)) or days <= 0:
        return jsonify({"error": "no retention_days configured or provided (?days=N)"}), 400
    items = _retention_candidates(days)
    return jsonify({
        "days": days,
        "count": len(items),
        "total_bytes": sum(i["size"] for i in items),
        "items": items,
    })


def retention_sweep_loop() -> None:
    """Background sweep — checked hourly, only acts while retention_enabled
    is on. Runs as a daemon thread started from main(); errors are logged
    and never crash the loop, matching the eventide-core scheduler's own
    firing-loop convention (modules/eventide-core/scheduler.py)."""
    while True:
        time.sleep(3600)
        try:
            with _settings_lock:
                enabled = _settings.get("retention_enabled")
                days = _settings.get("retention_days")
            if not enabled or not isinstance(days, (int, float)) or days <= 0:
                continue
            for item in _retention_candidates(days):
                try:
                    (_recordings_dir(item["source"]) / item["name"]).unlink()
                    print(f"[retention] deleted {item['source']}/{item['name']} "
                          f"(age {item['age_days']}d, {item['size']} bytes)", flush=True)
                except OSError as exc:
                    print(f"[retention] failed to delete {item['source']}/{item['name']}: {exc}", flush=True)
        except Exception as exc:  # keep the loop alive no matter what
            print(f"[retention] sweep error: {exc}", flush=True)


# ── Module asset files ────────────────────────────────────────────────────────
# Read-only access to files inside an installed module's directory.  Used by
# dashboard widgets that need a module-supplied asset — e.g. the orientation3d
# widget's STL model (manifest ui key "model", a path relative to the module
# root): /api/modules/<name>/files/gimbal.stl
@app.route("/api/modules/<name>/files/<path:relpath>")
def module_file(name, relpath):
    if name not in load_registry().get("modules", {}):
        return jsonify({"error": f"module not installed: {name}"}), 404
    root = (Path(cfg["packages_dir"]) / name).resolve()
    filepath = (root / relpath).resolve()
    if not filepath.is_relative_to(root):
        abort(400)
    if not filepath.is_file():
        abort(404)
    return send_file(filepath)

# ── Module manager ────────────────────────────────────────────────────────────
# Modules are GitHub repositories containing an eventide-module.json manifest
# (see docs/MODULES.md).  Installing a module is a background job:
#   clone → validate → deps → build → artifacts → conf.d → supervisor apply
# Each module gets its own /etc/supervisor/conf.d/module-<name>.conf, applied
# with supervisorctl reread/update.  Installed modules are tracked in a JSON
# registry (default /usr/local/eventide/modules.json).

MANIFEST_FILENAME = "eventide-module.json"
MODULE_INSTALL_DIR = "/usr/local/eventide/code"
MODULE_CONFIG_DIR  = "/usr/local/eventide/config"

_MODULE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_PROGRAM_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_ARG_NAME_RE = re.compile(r"^[a-z0-9_]+$")
_ARG_TYPES = ("str", "int", "float")
_UI_COMPONENT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_UI_TYPES = ("mjpeg", "form", "telemetry", "joystick", "table", "map", "recording", "orientation3d", "features", "master-record", "schedule-table")
_UI_REGIONS = ("sidebar", "center")
_UI_FIELD_KINDS = ("number", "slider", "toggle", "text", "select", "nudge")
_KNOWN_PLACEHOLDERS = (
    "install_dir", "config_dir", "module_dir", "recordings_dir",
    "recordings_subdir", "venv_dir", "venv_python",
)
_VENV_DIR_NAME = ".venv"
_SUPERVISOR_STATES = {
    "RUNNING", "STOPPED", "STARTING", "BACKOFF",
    "STOPPING", "EXITED", "FATAL", "UNKNOWN",
}
_JOB_LOG_CAP = 500

module_jobs: dict[str, dict] = {}
module_jobs_lock = threading.Lock()
install_lock = threading.Lock()   # one install job at a time


def _job_log(job: dict | None, line: str) -> None:
    if job is None:
        return  # copy operations outside install jobs have no job log
    with module_jobs_lock:
        job["log"].append(str(line))
        if len(job["log"]) > _JOB_LOG_CAP:
            del job["log"][: len(job["log"]) - _JOB_LOG_CAP]


def _job_status(job: dict, status: str) -> None:
    with module_jobs_lock:
        job["status"] = status


def _job_snapshot(job: dict) -> dict:
    with module_jobs_lock:
        return {
            "id": job["id"],
            "status": job["status"],
            "source_type": job.get("source_type", "git"),
            "repo_url": job["repo_url"],
            "module": job["module"],
            "created_at": job["created_at"],
            "finished_at": job["finished_at"],
            "error": job["error"],
            "warnings": list(job["warnings"]),
            "log": list(job["log"]),
        }


# ── Registry ──────────────────────────────────────────────────────────────────

def load_registry() -> dict:
    path = Path(cfg.get("modules_registry", "/usr/local/eventide/modules.json"))
    if not path.exists():
        return {"modules": {}}
    try:
        data = json.loads(path.read_text())
        if isinstance(data, dict) and isinstance(data.get("modules"), dict):
            return data
    except (json.JSONDecodeError, OSError):
        pass
    return {"modules": {}}


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def save_registry(registry: dict) -> None:
    path = Path(cfg["modules_registry"])
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(path, json.dumps(registry, indent=2) + "\n")


# ── Manifest validation ───────────────────────────────────────────────────────

def _is_str_list(value) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


def validate_manifest(m) -> list[str]:
    """Structural validation of an eventide-module.json manifest."""
    errors: list[str] = []
    if not isinstance(m, dict):
        return ["manifest is not a JSON object"]

    name = m.get("name")
    if not isinstance(name, str) or not _MODULE_NAME_RE.match(name):
        errors.append("'name' is required and must match ^[a-z0-9][a-z0-9-]*$")
    for field in ("version", "description"):
        if not isinstance(m.get(field), str) or not m.get(field):
            errors.append(f"'{field}' is required and must be a non-empty string")

    deps = m.get("dependencies", {})
    if not isinstance(deps, dict):
        errors.append("'dependencies' must be an object")
    else:
        for key in ("apt", "pip", "commands"):
            if key in deps and not _is_str_list(deps[key]):
                errors.append(f"'dependencies.{key}' must be a list of strings")
        req = deps.get("requirements")
        if req is not None and (
            not isinstance(req, str)
            or os.path.isabs(req)
            or ".." in Path(req).parts
        ):
            errors.append(
                "'dependencies.requirements' must be a relative path inside the repo"
            )
        ssp = deps.get("system_site_packages")
        if ssp is not None and not isinstance(ssp, bool):
            errors.append("'dependencies.system_site_packages' must be a boolean")

    inst = m.get("install", {})
    if not isinstance(inst, dict):
        errors.append("'install' must be an object")
    else:
        if "commands" in inst and not _is_str_list(inst["commands"]):
            errors.append("'install.commands' must be a list of strings")
        arts = inst.get("artifacts", {})
        if not isinstance(arts, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in arts.items()
        ):
            errors.append("'install.artifacts' must map source path → destination path")
        else:
            for dst in arts.values():
                # Destinations support the same placeholders as program
                # commands ({install_dir}, {module_dir}, ...) — expand
                # before checking for an absolute path.
                expanded = render_placeholders(
                    dst, m, name if isinstance(name, str) else "module"
                )
                if not os.path.isabs(expanded):
                    errors.append(f"artifact destination must be an absolute path: {dst}")

    sub = m.get("recordings_subdir")
    if sub is not None and (
        not isinstance(sub, str) or not sub or "/" in sub or sub in (".", "..")
    ):
        errors.append("'recordings_subdir' must be a single directory name")

    arg_names: set[str] = set()
    args = m.get("arguments", [])
    if not isinstance(args, list):
        errors.append("'arguments' must be a list")
    else:
        for a in args:
            if not isinstance(a, dict):
                errors.append("each argument must be an object")
                continue
            an = a.get("name")
            if not isinstance(an, str) or not _ARG_NAME_RE.match(an):
                errors.append("argument 'name' must match ^[a-z0-9_]+$")
                continue
            if an in arg_names:
                errors.append(f"duplicate argument name '{an}'")
            arg_names.add(an)
            if not isinstance(a.get("flag"), str) or not a.get("flag"):
                errors.append(f"argument '{an}' needs a 'flag' (e.g. \"--port\")")
            atype = a.get("type")
            if atype not in _ARG_TYPES:
                errors.append(f"argument '{an}' type must be one of {_ARG_TYPES}")
            if "default" not in a:
                errors.append(f"argument '{an}' needs a 'default'")
            elif atype == "int" and not isinstance(a["default"], int):
                errors.append(f"argument '{an}' default must be an int")
            elif atype == "float" and not isinstance(a["default"], (int, float)):
                errors.append(f"argument '{an}' default must be a number")
            elif atype == "str" and not isinstance(a["default"], str):
                errors.append(f"argument '{an}' default must be a string")

    sock_names: set[str] = set()
    sockets = m.get("sockets", [])
    if not isinstance(sockets, list):
        errors.append("'sockets' must be a list")
    else:
        seen_sock_names: set[str] = set()
        for s in sockets:
            if not isinstance(s, dict):
                errors.append("each socket must be an object")
                continue
            sn = s.get("name")
            if not isinstance(sn, str) or not sn:
                errors.append("each socket needs a 'name'")
                continue
            if sn in seen_sock_names:
                errors.append(f"duplicate socket name '{sn}'")
            if sn == "copy":
                # Reserved: /proxy/<module>/copy/<cid>/<socket>/... would clash.
                errors.append("socket name 'copy' is reserved")
            seen_sock_names.add(sn)
            sock_names.add(sn)
            stype = s.get("type")
            if stype not in ("tcp", "unix"):
                errors.append(f"socket '{sn}' type must be 'tcp' or 'unix'")
            elif stype == "tcp":
                # 'port' is optional: when omitted, eventide allocates one
                # from --port-pool at install time (copies of copyable
                # programs get their own per-copy ports).
                port = s.get("port")
                if port is not None and (
                    not isinstance(port, int) or not (1 <= port <= 65535)
                ):
                    errors.append(f"socket '{sn}' tcp 'port' must be 1-65535 when given")
            else:
                # 'path' is optional: when omitted, eventide generates one at
                # install time (copies of copyable programs always get
                # per-copy generated paths regardless).
                spath = s.get("path")
                if spath is not None and (
                    not isinstance(spath, str) or not spath.startswith("/")
                ):
                    errors.append(f"socket '{sn}' unix 'path' must be absolute when given")

    programs = m.get("programs")
    if not isinstance(programs, list) or not programs:
        errors.append("'programs' must be a non-empty list")
    else:
        seen_prog_names: set[str] = set()
        for p in programs:
            if not isinstance(p, dict):
                errors.append("each program must be an object")
                continue
            pn = p.get("name")
            if not isinstance(pn, str) or not _PROGRAM_NAME_RE.match(pn):
                errors.append("each program needs a 'name' matching ^[a-z0-9][a-z0-9_-]*$")
                continue
            if pn in seen_prog_names:
                errors.append(f"duplicate program name '{pn}'")
            seen_prog_names.add(pn)
            cmd = p.get("command")
            if not isinstance(cmd, str) or not cmd:
                errors.append(f"program '{pn}' needs a 'command'")
                continue
            for ph in re.findall(r"\{([^}]*)\}", cmd):
                if ph in _KNOWN_PLACEHOLDERS:
                    if ph == "recordings_subdir" and not m.get("recordings_subdir"):
                        errors.append(
                            f"program '{pn}' uses '{{recordings_subdir}}' but the "
                            "manifest declares no 'recordings_subdir'"
                        )
                    continue
                if ph.startswith("arg:"):
                    if ph[4:] not in arg_names:
                        errors.append(
                            f"program '{pn}' uses undeclared argument '{{{ph}}}'"
                        )
                elif ph.startswith("socket:"):
                    if ph[7:] not in sock_names:
                        errors.append(
                            f"program '{pn}' uses undeclared socket '{{{ph}}}'"
                        )
                else:
                    errors.append(f"program '{pn}' uses unknown placeholder '{{{ph}}}'")
            # A program may opt into being copyable by naming the argument
            # that identifies a unique copy (e.g. the serial port).  Without
            # this key the program runs exactly once, as before.
            pspec = p.get("instance")
            if pspec is not None:
                if not isinstance(pspec, dict):
                    errors.append(f"program '{pn}' 'instance' must be an object")
                else:
                    ia = pspec.get("argument")
                    if not isinstance(ia, str) or not ia:
                        errors.append(
                            f"program '{pn}' instance.argument is required and "
                            "must name an argument"
                        )
                    else:
                        idecl = next(
                            (a for a in args
                             if isinstance(a, dict) and a.get("name") == ia),
                            None,
                        )
                        if idecl is None:
                            errors.append(
                                f"program '{pn}' instance.argument references "
                                f"undeclared argument '{ia}'"
                            )
                        elif idecl.get("type") not in ("str", "int"):
                            errors.append(
                                f"program '{pn}' instance.argument '{ia}' must "
                                "be of type str or int"
                            )
                    if "label" in pspec and not isinstance(pspec["label"], str):
                        errors.append(f"program '{pn}' instance.label must be a string")

    ui = m.get("ui", [])
    if not isinstance(ui, list):
        errors.append("'ui' must be a list")
    else:
        tcp_sock_names = {
            s.get("name") for s in (m.get("sockets") or [])
            if isinstance(s, dict) and s.get("type") == "tcp"
        }

        def _check_sock(cid, value, where):
            if not isinstance(value, str) or not value:
                errors.append(f"ui '{cid}' needs a socket name for '{where}'")
            elif value not in tcp_sock_names:
                errors.append(
                    f"ui '{cid}' references undeclared tcp socket '{value}' ({where})"
                )

        def _is_path(value):
            return isinstance(value, str) and value.startswith("/")

        seen_ui_ids: set[str] = set()
        for comp in ui:
            if not isinstance(comp, dict):
                errors.append("each ui component must be an object")
                continue
            cid = comp.get("id")
            if not isinstance(cid, str) or not _UI_COMPONENT_ID_RE.match(cid):
                errors.append(
                    "each ui component needs an 'id' matching ^[a-z0-9][a-z0-9_-]*$"
                )
                continue
            if cid in seen_ui_ids:
                errors.append(f"duplicate ui component id '{cid}'")
            seen_ui_ids.add(cid)
            ctype = comp.get("type")
            if ctype not in _UI_TYPES:
                errors.append(f"ui '{cid}' type must be one of {_UI_TYPES}")
                continue
            if comp.get("region", "sidebar") not in _UI_REGIONS:
                errors.append(f"ui '{cid}' region must be one of {_UI_REGIONS}")
            if "default" in comp and not isinstance(comp["default"], bool):
                errors.append(f"ui '{cid}' default must be a boolean")
            if "title" in comp and not isinstance(comp["title"], str):
                errors.append(f"ui '{cid}' title must be a string")

            if ctype == "mjpeg":
                _check_sock(cid, comp.get("socket"), "socket")
                if not _is_path(comp.get("path")):
                    errors.append(f"ui '{cid}' needs a 'path' like '/stream'")
            elif ctype == "form":
                _check_sock(cid, comp.get("socket"), "socket")
                if "method" in comp and comp["method"] not in ("PUT", "POST"):
                    errors.append(f"ui '{cid}' method must be PUT or POST")
                fields = comp.get("fields")
                if not isinstance(fields, list) or not fields:
                    errors.append(f"ui '{cid}' needs a non-empty 'fields' list")
                else:
                    for f in fields:
                        if not isinstance(f, dict) or not isinstance(f.get("key"), str):
                            errors.append(f"ui '{cid}' field needs a 'key'")
                            continue
                        kind = f.get("kind", "number")
                        if kind not in _UI_FIELD_KINDS:
                            errors.append(
                                f"ui '{cid}' field '{f.get('key')}' kind must be "
                                f"one of {_UI_FIELD_KINDS}"
                            )
                        if kind == "select" and not _is_str_list(f.get("options")):
                            errors.append(
                                f"ui '{cid}' select field '{f['key']}' needs "
                                "'options' (list of strings)"
                            )
            elif ctype == "telemetry":
                _check_sock(cid, comp.get("socket"), "socket")
                if not _is_path(comp.get("get")):
                    errors.append(f"ui '{cid}' needs a 'get' path")
                rows = comp.get("rows")
                if not isinstance(rows, list) or not rows:
                    errors.append(f"ui '{cid}' needs a non-empty 'rows' list")
                elif not all(
                    isinstance(r, dict)
                    and isinstance(r.get("label"), str)
                    and isinstance(r.get("path"), str)
                    for r in rows
                ):
                    errors.append(f"ui '{cid}' rows must all have {{label, path}}")
            elif ctype == "recording":
                _check_sock(cid, comp.get("socket"), "socket")
                if not _is_path(comp.get("get")):
                    errors.append(f"ui '{cid}' needs a 'get' path")
                if not _is_path(comp.get("put")):
                    errors.append(f"ui '{cid}' needs a 'put' path")
                dur = comp.get("duration")
                if dur is not None:
                    if not isinstance(dur, dict):
                        errors.append(f"ui '{cid}' duration must be an object")
                    else:
                        for dk in ("default", "min", "max"):
                            if dk in dur and not isinstance(dur[dk], (int, float)):
                                errors.append(
                                    f"ui '{cid}' duration.{dk} must be a number"
                                )
                        if "key" in dur and not isinstance(dur["key"], str):
                            errors.append(f"ui '{cid}' duration.key must be a string")
                        if "label" in dur and not isinstance(dur["label"], str):
                            errors.append(f"ui '{cid}' duration.label must be a string")
            elif ctype == "joystick":
                _check_sock(cid, comp.get("socket"), "socket")
                if not _is_path(comp.get("put")):
                    errors.append(f"ui '{cid}' needs a 'put' path")
                frames = comp.get("frames")
                if frames is not None and (
                    not isinstance(frames, list)
                    or not frames
                    or not all(isinstance(f, dict) and isinstance(f.get("value"), str)
                               for f in frames)
                ):
                    errors.append(f"ui '{cid}' frames must be a non-empty list of {{value, label?, offset?}}")
            elif ctype == "table":
                _check_sock(cid, comp.get("socket"), "socket")
                if not _is_path(comp.get("get")):
                    errors.append(f"ui '{cid}' needs a 'get' path")
                cols = comp.get("columns")
                if not isinstance(cols, list) or not cols:
                    errors.append(f"ui '{cid}' needs a non-empty 'columns' list")
                ra = comp.get("row_action")
                if ra is not None and (
                    not isinstance(ra, dict)
                    or not _is_path(ra.get("path"))
                    or not isinstance(ra.get("key"), str)
                ):
                    errors.append(f"ui '{cid}' row_action needs {{path, key}}")
            elif ctype == "map":
                for binding in ("track", "adsb"):
                    b = comp.get(binding)
                    if b is None:
                        continue
                    if not isinstance(b, dict):
                        errors.append(f"ui '{cid}' {binding} must be an object")
                        continue
                    _check_sock(cid, b.get("socket"), f"{binding}.socket")
                    if not _is_path(b.get("get")):
                        errors.append(f"ui '{cid}' {binding} needs a 'get' path")
    return errors


def conflict_errors(manifest: dict, registry: dict) -> list[str]:
    """Check the manifest against already-installed modules."""
    errors: list[str] = []
    installed = registry.get("modules", {})
    name = manifest["name"]
    if name in installed:
        errors.append(
            f"module '{name}' is already installed (uninstall it first to reinstall)"
        )
    existing_programs = {
        pn for e in installed.values() for pn in _entry_program_names(e)
    }
    for p in manifest.get("programs", []):
        if p["name"] in existing_programs:
            errors.append(
                f"program name '{p['name']}' is already used by another installed module"
            )
    existing_subs = {
        e["manifest"].get("recordings_subdir"): ename
        for ename, e in installed.items()
        if e["manifest"].get("recordings_subdir")
    }
    sub = manifest.get("recordings_subdir")
    if sub and sub in existing_subs:
        errors.append(
            f"recordings_subdir '{sub}' is already used by module "
            f"'{existing_subs[sub]}'"
        )
    existing_ports: dict[int, str] = {}
    for ename, e in installed.items():
        for s in e["manifest"].get("sockets", []):
            if s.get("type") == "tcp" and isinstance(s.get("port"), int):
                existing_ports.setdefault(s["port"], ename)
        for prog_copies in (e.get("copies") or {}).values():
            for c in (prog_copies or {}).values():
                for s in (c or {}).get("sockets", []):
                    if isinstance(s, dict) and s.get("type") == "tcp" and isinstance(s.get("port"), int):
                        existing_ports.setdefault(s["port"], ename)
    for s in manifest.get("sockets", []):
        if (
            s.get("type") == "tcp"
            and isinstance(s.get("port"), int)
            and s["port"] in existing_ports
        ):
            errors.append(
                f"socket port {s['port']} is already used by module "
                f"'{existing_ports[s['port']]}'"
            )
    return errors


# ── Port allocation ───────────────────────────────────────────────────────────
# TCP ports are platform-assigned: a module socket may request an explicit
# 'port' (honoured if free), but the default is to leave it out and let
# eventide pick one from --port-pool.  The allocated port is written back into
# the manifest at install time (so modules.json, /api/modules, and every later
# re-render all see the same number); copies of copyable programs get their
# own pool-allocated ports at copy-creation time, stored on the copy.

def _port_pool() -> range:
    try:
        start_s, end_s = str(cfg.get("port_pool", "8100-8199")).split("-", 1)
        return range(int(start_s), int(end_s) + 1)
    except ValueError:
        raise RuntimeError(
            f"invalid --port-pool {cfg.get('port_pool')!r} (expected 'start-end')"
        )


def _port_free(port: int) -> bool:
    # A bind test catches anything the registry doesn't know about
    # (base services, other software on the payload).
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind(("0.0.0.0", port))
        except OSError:
            return False
    return True


def _used_ports(registry: dict, extra_manifest: dict | None = None) -> set[int]:
    """Every TCP port already claimed: baked manifests + all copy sockets."""
    used: set[int] = set()
    manifests = [e.get("manifest", {}) for e in registry.get("modules", {}).values()]
    if extra_manifest is not None:
        manifests.append(extra_manifest)
    for m in manifests:
        for s in m.get("sockets", []):
            if isinstance(s, dict) and isinstance(s.get("port"), int):
                used.add(s["port"])
    for entry in registry.get("modules", {}).values():
        for prog_copies in (entry.get("copies") or {}).values():
            for c in (prog_copies or {}).values():
                for s in (c or {}).get("sockets", []):
                    if isinstance(s, dict) and isinstance(s.get("port"), int):
                        used.add(s["port"])
    return used


def _allocate_one_port(used: set[int], job: dict | None, sock_name: str) -> int:
    for port in _port_pool():
        if port in used or not _port_free(port):
            continue
        _job_log(job, f"allocated tcp port {port} to socket '{sock_name}'")
        return port
    raise RuntimeError(
        f"no free port in pool {cfg.get('port_pool')} "
        f"for socket '{sock_name}'"
    )


def _allocate_ports(manifest: dict, registry: dict, job: dict) -> None:
    """Assign TCP ports to the manifest's sockets that don't declare one."""
    used = _used_ports(registry, extra_manifest=manifest)
    for s in manifest.get("sockets", []):
        if not (isinstance(s, dict) and s.get("type") == "tcp" and s.get("port") is None):
            continue
        s["port"] = _allocate_one_port(used, job, s.get("name"))
        used.add(s["port"])


def _generate_unix_paths(manifest: dict, module_name: str, job: dict | None) -> None:
    """Fill in generated paths for unix sockets that don't declare one
    (the base programs' sockets — copies always get per-copy paths)."""
    for s in manifest.get("sockets", []):
        if isinstance(s, dict) and s.get("type") == "unix" and not s.get("path"):
            s["path"] = f"/tmp/eventide-{module_name}-{s.get('name')}.sock"
            _job_log(job, f"generated unix path {s['path']} for socket '{s.get('name')}'")


# ── Program copies (per-program instancing) ───────────────────────────────────
# A program whose manifest entry declares `instance: {"argument": "<arg>"}` is
# COPYABLE: beyond the base program (which always runs once, with the
# argument's default and the module-level sockets), the operator can add
# copies of just that program — one per value of the instance argument (e.g.
# one per serial port).  Copies live on the registry entry as
# {"copies": {"<program>": {"<cid>": {...}}}}; each copy carries its argument
# values and its own resolved sockets, and is rendered into the module's
# single conf file as <program>-<cid> right after its base program.

def _copy_id(value) -> str | None:
    """Slug identifying a copy, derived from its value
    (/dev/ttyS1 → dev-ttys1).  None when the value has no usable characters."""
    slug = re.sub(r"[^a-z0-9]+", "-", str(value).lower()).strip("-")
    return slug or None


def _copy_program_name(program: str, cid: str) -> str:
    return f"{program}-{cid}"


def _program_socket_names(program: dict) -> list[str]:
    """Socket names a program's command/directory references via {socket:<name>}."""
    text = str(program.get("command", "")) + str(program.get("directory", ""))
    return re.findall(r"\{socket:([^}]*)\}", text)


def _entry_program_names(entry: dict) -> list[str]:
    """All supervisor program names a registry entry owns (base + copies)."""
    manifest = entry.get("manifest", {})
    names = [
        p["name"] for p in manifest.get("programs", [])
        if isinstance(p, dict) and "name" in p
    ]
    for prog, copies in (entry.get("copies") or {}).items():
        names.extend(_copy_program_name(prog, cid) for cid in (copies or {}))
    return names


def _copy_recordings_subdir(manifest: dict, program: dict, cid: str) -> str | None:
    """A copy records to <recordings_subdir>-<cid> — but only when its
    program actually references the recordings dir."""
    sub = manifest.get("recordings_subdir")
    if not isinstance(sub, str) or not sub:
        return None
    text = str(program.get("command", "")) + str(program.get("directory", ""))
    if "{recordings_subdir}" not in text:
        return None
    return f"{sub}-{cid}"


def _copy_manifest(manifest: dict, program: dict, copy: dict) -> dict:
    """The manifest overlaid with a copy's values, for rendering the copy's
    program block: the copy's argument values become the defaults, its
    resolved sockets override the same-named module sockets, and the
    recordings subdir gains the -<cid> suffix when the program uses it."""
    eff = dict(manifest)
    copy_sock_names = {
        s.get("name") for s in copy.get("sockets", []) if isinstance(s, dict)
    }
    eff["sockets"] = list(copy.get("sockets", [])) + [
        s for s in manifest.get("sockets", [])
        if isinstance(s, dict) and s.get("name") not in copy_sock_names
    ]
    values = copy.get("args", {})
    eff["arguments"] = [
        {**a, "default": values[a["name"]]}
        if isinstance(a, dict) and a.get("name") in values else a
        for a in manifest.get("arguments", [])
    ]
    sub = _copy_recordings_subdir(manifest, program, copy["id"])
    if sub:
        eff["recordings_subdir"] = sub
    return eff


def _setup_copy_sockets(manifest: dict, module_name: str, program: dict,
                        registry: dict, copy: dict, job: dict | None) -> None:
    """Resolve a copy's sockets: a fresh pool TCP port and a generated unix
    path per socket its program references.  (Explicit 'port'/'path' values
    belong to the base program — copies always allocate/generate.)"""
    used = _used_ports(registry)
    by_name = {
        s.get("name"): s for s in manifest.get("sockets", []) if isinstance(s, dict)
    }
    resolved = []
    for sname in dict.fromkeys(_program_socket_names(program)):
        s = by_name.get(sname)
        if s is None:
            continue  # validation catches undeclared sockets at install
        s2 = dict(s)
        if s2.get("type") == "tcp":
            s2["port"] = _allocate_one_port(used, job, sname)
            used.add(s2["port"])
        else:
            s2["path"] = (
                f"/tmp/eventide-{module_name}-{copy['id']}-{sname}.sock"
            )
        resolved.append(s2)
    copy["sockets"] = resolved


def _build_copy(manifest: dict, module_name: str, program: dict,
                registry: dict, value, args: dict | None,
                job: dict | None) -> dict:
    """Validate and assemble a new copy of a copyable program (no side
    effects: registry untouched, no conf written)."""
    spec = program.get("instance") or {}
    cid = _copy_id(value)
    if cid is None:
        raise RuntimeError(f"copy value {value!r} produces an empty copy id")
    entry = registry.get("modules", {}).get(module_name) or {}
    existing = ((entry.get("copies") or {}).get(program["name"])) or {}
    for other in existing.values():
        if (other or {}).get("value") == value:
            raise RuntimeError(f"a copy with value {value!r} already exists")
        if (other or {}).get("id") == cid:
            raise RuntimeError(
                f"copy value {value!r} collides with existing copy "
                f"'{cid}' ({(other or {}).get('value')!r})"
            )

    pname = _copy_program_name(program["name"], cid)
    taken = {
        pn
        for e in registry.get("modules", {}).values()
        for pn in _entry_program_names(e)
    }
    if pname in taken:
        raise RuntimeError(
            f"program name '{pname}' is already used by another module"
        )

    copy = {
        "id": cid,
        "value": value,
        "args": {
            a["name"]: a.get("default")
            for a in manifest.get("arguments", [])
            if isinstance(a, dict) and "name" in a
        },
        "sockets": [],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    copy["args"][spec.get("argument")] = value
    if args:
        copy["args"].update(args)
        copy["args"][spec.get("argument")] = value  # pinned
    _setup_copy_sockets(manifest, module_name, program, registry, copy, job)
    return copy


def _render_module_conf(name: str, entry: dict) -> None:
    """Render and write the module's supervisor conf: base programs plus all
    copies, from the registry entry's manifest and copies map."""
    manifest = entry["manifest"]
    conf_file = entry.get("conf_file") or str(
        Path(cfg["supervisor_conf_d"]) / f"module-{name}.conf"
    )
    _atomic_write(
        Path(conf_file),
        render_module_conf(
            manifest, name, entry.get("repo_url", ""),
            copies=entry.get("copies"),
        ),
    )


# ── Config rendering ──────────────────────────────────────────────────────────

def render_placeholders(text: str, manifest: dict, module_name: str) -> str:
    venv_dir = Path(cfg["packages_dir"]) / module_name / _VENV_DIR_NAME
    out = text
    for arg in manifest.get("arguments") or []:
        if not isinstance(arg, dict) or "name" not in arg:
            continue  # tolerate malformed manifests during validation
        out = out.replace("{arg:%s}" % arg["name"], str(arg.get("default", "")))
    for sock in manifest.get("sockets") or []:
        if not isinstance(sock, dict) or "name" not in sock:
            continue  # tolerate malformed manifests during validation
        # tcp → the allocated/declared port, unix → the socket path.
        value = sock.get("path") if sock.get("type") == "unix" else sock.get("port")
        out = out.replace("{socket:%s}" % sock["name"], str(value or ""))
    out = out.replace("{install_dir}", MODULE_INSTALL_DIR)
    out = out.replace("{config_dir}", MODULE_CONFIG_DIR)
    out = out.replace("{module_dir}", str(Path(cfg["packages_dir"]) / module_name))
    out = out.replace("{recordings_dir}", current_recordings_dir())
    sub = manifest.get("recordings_subdir")
    if isinstance(sub, str) and sub:
        out = out.replace(
            "{recordings_subdir}", str(Path(current_recordings_dir()) / sub)
        )
    out = out.replace("{venv_dir}", str(venv_dir))
    out = out.replace("{venv_python}", str(venv_dir / "bin" / "python3"))
    return out


def _program_conf_lines(p: dict, manifest: dict, module_name: str,
                        suffix: str = "") -> list[str]:
    """One [program:...] block.  suffix is "-<cid>" for copies of copyable
    programs; copies render from a copy-overlaid manifest (see
    _copy_manifest) but share the base program's supervisor settings."""
    lines = [f"[program:{p['name']}{suffix}]"]
    lines.append(f"command={render_placeholders(p['command'], manifest, module_name)}")
    lines.append(
        "directory="
        + render_placeholders(p.get("directory", "{install_dir}"), manifest, module_name)
    )
    lines.append(f"autostart={'true' if p.get('autostart', True) else 'false'}")
    lines.append(f"autorestart={'true' if p.get('autorestart', True) else 'false'}")
    lines.append(f"startretries={int(p.get('startretries', 10000))}")
    lines.append(f"priority={int(p.get('priority', 10))}")
    user = p.get("user", "root")
    lines.append(f"user={user}")
    # supervisord gives programs a bare environment — unlike systemd it
    # does not set HOME, which breaks tools that need a per-user dir
    # (e.g. MAVProxy's ~/.mavproxy).  Provide it explicitly.
    home = "/root" if user == "root" else f"/home/{user}"
    lines.append(f'environment=HOME="{home}"')
    lines.append("stdout_logfile=/var/log/supervisor/%(program_name)s.log")
    lines.append("")
    return lines


def render_module_conf(manifest: dict, module_name: str, repo_url: str,
                       copies: dict | None = None) -> str:
    lines = [
        f"; Generated by the eventide module manager from {repo_url}",
        "; Do not edit by hand — changes are lost on reinstall.",
    ]
    for p in manifest["programs"]:
        lines.extend(_program_conf_lines(p, manifest, module_name))
        # Copies of this program (per-program instancing) render right after
        # their base program, named <program>-<cid>.
        for copy in ((copies or {}).get(p["name"]) or {}).values():
            lines.extend(
                _program_conf_lines(
                    p, _copy_manifest(manifest, p, copy), module_name,
                    suffix=f"-{copy['id']}",
                )
            )
    return "\n".join(lines)


# ── Per-module Python virtual environments ────────────────────────────────────
# Each module that uses Python gets its own venv at <module_dir>/.venv so
# modules can never break each other's dependencies.  Created with
# --system-site-packages by default so apt-provided Python libraries
# (e.g. python3-picamera2) stay visible; opt out per module with
# dependencies.system_site_packages = false.  Supervisor programs use the
# {venv_python} / {venv_dir} placeholders to run inside the venv.

def _module_requirements_path(deps: dict, module_dir: Path) -> Path | None:
    """Resolve the module's pip requirements file, or None if it has none."""
    declared = deps.get("requirements")
    if declared:
        path = module_dir / declared
        if not path.exists():
            raise RuntimeError(f"requirements file not found: {declared}")
        return path
    default = module_dir / "requirements.txt"
    return default if default.exists() else None


def _create_venv(job: dict, venv_dir: Path, system_site_packages: bool) -> None:
    if (venv_dir / "bin" / "python3").exists():
        _job_log(job, f"venv already exists at {venv_dir} — reusing")
        return
    argv = ["python3", "-m", "venv"]
    if system_site_packages:
        argv.append("--system-site-packages")
    argv.append(str(venv_dir))
    _run_logged_argv(job, argv, timeout=300)
    if not (venv_dir / "bin" / "pip").exists():
        raise RuntimeError(f"venv creation did not produce pip: {venv_dir}")


# ── Shell helpers ─────────────────────────────────────────────────────────────

def _module_env() -> dict:
    """Environment for module job commands.

    The dashboard runs under systemd with a minimal PATH, so toolchains
    installed per-user (rustup → ~/.cargo/bin) are invisible to install
    commands even though they exist on the device.  Re-add well-known
    cargo bin dirs to PATH, and point CARGO_HOME/RUSTUP_HOME at the same
    user's dirs so rustup's shim binaries find their toolchains when the
    toolchain belongs to a non-root user.
    """
    env = os.environ.copy()
    candidates = [Path.home() / ".cargo", Path("/usr/local/cargo")]
    candidates += sorted(Path("/home").glob("*/.cargo"))
    extra: list[str] = []
    for cargo_home in candidates:
        if not (cargo_home / "bin").is_dir():
            continue
        extra.append(str(cargo_home / "bin"))
        rustup_home = cargo_home.parent / ".rustup"
        if rustup_home.is_dir():
            env.setdefault("CARGO_HOME", str(cargo_home))
            env.setdefault("RUSTUP_HOME", str(rustup_home))
    if extra:
        env["PATH"] = os.pathsep.join([*extra, env.get("PATH", "")])
    return env


def _run_logged_argv(job: dict, argv: list[str], cwd=None, timeout=600) -> str:
    _job_log(job, "$ " + shlex.join(argv))
    try:
        proc = subprocess.run(
            argv, cwd=cwd, capture_output=True, text=True, timeout=timeout,
            env=_module_env(),
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"command timed out after {timeout}s: {shlex.join(argv)}")
    except FileNotFoundError:
        raise RuntimeError(f"command not found: {argv[0]}")
    for line in (proc.stdout + proc.stderr).splitlines():
        _job_log(job, line)
    if proc.returncode != 0:
        raise RuntimeError(f"command failed (exit {proc.returncode}): {shlex.join(argv)}")
    return proc.stdout


def _run_logged_shell(job: dict, command: str, cwd=None, timeout=600) -> str:
    return _run_logged_argv(job, ["/bin/bash", "-c", command], cwd=cwd, timeout=timeout)


def _https_to_ssh(url: str) -> str | None:
    m = re.match(r"^https?://github\.com/([^/]+)/([^/]+?)(?:\.git)?/?$", url)
    if m:
        return f"git@github.com:{m.group(1)}/{m.group(2)}.git"
    return None


def _clone_repo(repo_url: str, ref: str | None, dest: Path, job: dict) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    base = ["git", "clone", "--depth", "1"]
    if ref:
        base += ["--branch", ref]
    try:
        _run_logged_argv(job, [*base, repo_url, str(dest)], timeout=180)
        return
    except RuntimeError as exc:
        ssh_url = _https_to_ssh(repo_url)
        if not ssh_url:
            raise
        _job_log(job, f"HTTPS clone failed ({exc}); retrying over SSH: {ssh_url}")
        shutil.rmtree(dest, ignore_errors=True)
        _run_logged_argv(job, [*base, ssh_url, str(dest)], timeout=180)


def _git_rev(repo_dir: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=15,
        )
        return proc.stdout.strip() or None
    except (subprocess.TimeoutExpired, OSError):
        return None


def _extract_zip(zip_path: Path, dest: Path, job: dict) -> Path:
    """Extract an uploaded module zip into `dest` and return the directory
    that contains eventide-module.json — either the zip root, or a single
    top-level folder as produced by GitHub's "Download ZIP" button."""
    try:
        archive = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile:
        raise RuntimeError("uploaded file is not a valid zip archive")
    with archive:
        names = archive.namelist()
        for member in names:
            parts = Path(member).parts
            if member.startswith("/") or ".." in parts:
                raise RuntimeError(f"unsafe path in zip: {member}")
        archive.extractall(dest)
    _job_log(job, f"extracted {zip_path.name} ({len(names)} entries)")

    if (dest / MANIFEST_FILENAME).exists():
        return dest
    top = [p for p in dest.iterdir() if p.name != "__MACOSX"]
    dirs = [p for p in top if p.is_dir()]
    if len(top) == 1 and len(dirs) == 1 and (dirs[0] / MANIFEST_FILENAME).exists():
        return dirs[0]
    raise RuntimeError(
        f"{MANIFEST_FILENAME} not found at the zip root or in a single "
        "top-level folder"
    )


# ── Supervisor control ────────────────────────────────────────────────────────

def _supervisorctl(*args, timeout=30) -> tuple[int, str]:
    proc = subprocess.run(
        ["supervisorctl", *args], capture_output=True, text=True, timeout=timeout
    )
    return proc.returncode, (proc.stdout + proc.stderr).strip()


def _supervisor_apply(job: dict) -> None:
    """Apply conf.d changes via supervisorctl reread + update."""
    if not shutil.which("supervisorctl"):
        job["warnings"].append("supervisorctl not found; skipped reread/update")
        _job_log(job, "WARNING: supervisorctl not found — skipping reread/update")
        return
    for args in (("reread",), ("update",)):
        rc, out = _supervisorctl(*args)
        _job_log(job, f"$ supervisorctl {' '.join(args)}")
        for line in out.splitlines():
            _job_log(job, line)
        if rc != 0:
            raise RuntimeError(f"supervisorctl {' '.join(args)} failed: {out}")


def supervisor_statuses() -> dict[str, dict]:
    """Parse `supervisorctl status` into {program: {status, description}}."""
    if not shutil.which("supervisorctl"):
        return {}
    try:
        _, out = _supervisorctl("status")
    except (subprocess.TimeoutExpired, OSError):
        return {}
    result: dict[str, dict] = {}
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) >= 2 and parts[1] in _SUPERVISOR_STATES:
            result[parts[0]] = {
                "status": parts[1],
                "description": parts[2] if len(parts) > 2 else "",
            }
    return result


def _verify_programs(job: dict, manifest: dict) -> None:
    if not shutil.which("supervisorctl"):
        job["warnings"].append("supervisorctl not available; skipped program verification")
        return
    wanted = [p["name"] for p in manifest.get("programs", [])]
    states: dict[str, str | None] = {}
    deadline = time.time() + 10
    while time.time() < deadline:
        statuses = supervisor_statuses()
        states = {w: statuses.get(w, {}).get("status") for w in wanted}
        if states and all(s == "RUNNING" for s in states.values()):
            _job_log(job, "all programs RUNNING")
            return
        time.sleep(1)
    for w, s in states.items():
        if s != "RUNNING":
            job["warnings"].append(
                f"program '{w}' is {s or 'unknown'} after install "
                "(check the SUPERVISOR tab — hardware may be absent)"
            )
            _job_log(job, f"WARNING: program '{w}' is {s or 'unknown'}")


# ── Install job ───────────────────────────────────────────────────────────────

def _run_install_job(job: dict) -> None:
    staging: Path | None = None
    module_dir: Path | None = None
    copied_artifacts: list[str] = []
    conf_path: Path | None = None
    name: str | None = None
    registered = False
    try:
        # ── Acquire source & validate ─────────────────────────────────────
        staging = Path(cfg["packages_dir"]) / f".staging-{job['id']}"
        if job.get("source_type") == "zip":
            _job_status(job, "extracting")
            staging.mkdir(parents=True, exist_ok=True)
            module_root = _extract_zip(Path(job["zip_path"]), staging, job)
        elif job.get("source_type") == "local":
            _job_status(job, "copying")
            local_root = Path(job["repo_url"])
            if not local_root.is_dir():
                raise RuntimeError(f"local module path does not exist: {local_root}")
            shutil.copytree(local_root, staging, dirs_exist_ok=True)
            module_root = staging
        else:
            _job_status(job, "cloning")
            _clone_repo(job["repo_url"], job.get("ref"), staging, job)
            module_root = staging

        manifest_path = module_root / MANIFEST_FILENAME
        if not manifest_path.exists():
            raise RuntimeError(f"{MANIFEST_FILENAME} not found in repository root")
        try:
            manifest = json.loads(manifest_path.read_text())
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"{MANIFEST_FILENAME} is not valid JSON: {exc}")
        errors = validate_manifest(manifest)
        if errors:
            raise RuntimeError("invalid manifest: " + "; ".join(errors))

        name = manifest["name"]
        job["module"] = name
        registry = load_registry()
        errors = conflict_errors(manifest, registry)
        if errors:
            raise RuntimeError("; ".join(errors))
        # Allocate TCP ports + generate unix socket paths before anything
        # renders the manifest (copies of copyable programs get their own
        # per-copy ports/paths later, at copy-creation time).
        _allocate_ports(manifest, registry, job)
        _generate_unix_paths(manifest, name, job)

        module_dir = Path(cfg["packages_dir"]) / name
        if module_dir.exists():
            # Not in the registry (checked above) → leftover from a failed
            # install; safe to replace.
            shutil.rmtree(module_dir)
        if module_root != staging:
            # Zip with a top-level folder: move just the module root out.
            shutil.move(str(module_root), str(module_dir))
            shutil.rmtree(staging, ignore_errors=True)
        else:
            shutil.move(str(staging), str(module_dir))
        staging = None
        commit = _git_rev(module_dir)
        _job_log(job, f"acquired {job['repo_url']} ({commit or 'unknown commit'})")

        # ── Dependencies ──────────────────────────────────────────────────
        _job_status(job, "deps")
        deps = manifest.get("dependencies", {})
        if deps.get("apt"):
            _run_logged_argv(
                job, ["apt-get", "install", "-y", *deps["apt"]], timeout=600
            )

        # Python packages always go into the module's own venv — never
        # system-wide — so modules can't break each other's dependencies.
        venv_dir = module_dir / _VENV_DIR_NAME
        req_path = _module_requirements_path(deps, module_dir)
        pip_pkgs = deps.get("pip", [])
        venv_referenced = any(
            "{venv_" in p.get("command", "") or "{venv_" in p.get("directory", "")
            for p in manifest.get("programs", [])
        ) or any(
            "{venv_" in cmd
            for cmd in (
                deps.get("commands", [])
                + manifest.get("install", {}).get("commands", [])
            )
        )
        if req_path is not None or pip_pkgs or venv_referenced:
            _create_venv(job, venv_dir, deps.get("system_site_packages", True))
            venv_pip = str(venv_dir / "bin" / "pip")
            if req_path is not None:
                _run_logged_argv(
                    job, [venv_pip, "install", "-r", str(req_path)],
                    cwd=module_dir, timeout=600,
                )
            if pip_pkgs:
                _run_logged_argv(
                    job, [venv_pip, "install", *pip_pkgs],
                    cwd=module_dir, timeout=600,
                )

        for cmd in deps.get("commands", []):
            _run_logged_shell(
                job, render_placeholders(cmd, manifest, name), cwd=module_dir
            )

        # ── Build ─────────────────────────────────────────────────────────
        _job_status(job, "building")
        inst = manifest.get("install", {})
        for cmd in inst.get("commands", []):
            # Compilations (cargo build --release & co.) legitimately take a
            # long time on-device — allow 30 min per build command.
            _run_logged_shell(
                job, render_placeholders(cmd, manifest, name),
                cwd=module_dir, timeout=1800,
            )

        # ── Artifacts & recordings dir ────────────────────────────────────
        _job_status(job, "artifacts")
        for src, dst in inst.get("artifacts", {}).items():
            src_path = module_dir / src
            if not src_path.exists():
                raise RuntimeError(f"artifact not found after build: {src}")
            dst_path = Path(render_placeholders(dst, manifest, name))
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_path, dst_path)
            copied_artifacts.append(str(dst_path))
            _job_log(job, f"copied {src} → {dst_path}")
        sub = manifest.get("recordings_subdir")
        if sub:
            rec_dir = Path(current_recordings_dir()) / sub
            rec_dir.mkdir(parents=True, exist_ok=True)
            _job_log(job, f"created recordings dir {rec_dir}")
        for s in manifest.get("sockets", []):
            # Unix socket paths may point into a directory that doesn't exist
            # yet (e.g. /run/eventide/<module>/...) — create the parent.
            if s.get("type") == "unix" and isinstance(s.get("path"), str):
                Path(s["path"]).parent.mkdir(parents=True, exist_ok=True)

        # ── Supervisor config ─────────────────────────────────────────────
        _job_status(job, "configuring")
        conf_path = Path(cfg["supervisor_conf_d"]) / f"module-{name}.conf"
        _atomic_write(
            conf_path,
            render_module_conf(manifest, name, job["repo_url"]),
        )
        _job_log(job, f"wrote {conf_path}")
        _supervisor_apply(job)

        # ── Verify & register ─────────────────────────────────────────────
        _job_status(job, "verifying")
        _verify_programs(job, manifest)

        registry = load_registry()
        registry.setdefault("modules", {})[name] = {
            "manifest": manifest,
            "repo_url": job["repo_url"],
            "ref": job.get("ref"),
            "commit": commit,
            "installed_at": datetime.now(timezone.utc).isoformat(),
            "artifacts": copied_artifacts,
            "conf_file": str(conf_path),
            # Copies of copyable programs (per-program instancing) are added
            # later via the copies API.
            "copies": {},
        }
        save_registry(registry)
        registered = True
        _job_status(job, "done")
        _job_log(job, f"module '{name}' installed successfully")

    except Exception as exc:  # noqa: BLE001 — any failure must roll back cleanly
        job["error"] = str(exc)
        _job_log(job, f"ERROR: {exc}")
        _job_log(job, "rolling back partial install")
        if conf_path is not None and conf_path.exists():
            conf_path.unlink()
            _supervisor_apply(job)
        for artifact in copied_artifacts:
            Path(artifact).unlink(missing_ok=True)
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
        if module_dir is not None and module_dir.exists():
            shutil.rmtree(module_dir, ignore_errors=True)
        if name is not None and registered:
            registry = load_registry()
            if registry.get("modules", {}).pop(name, None) is not None:
                save_registry(registry)
        _job_status(job, "failed")
    finally:
        if job.get("zip_path"):
            # Uploaded zips are temporary — always remove after the job.
            Path(job["zip_path"]).unlink(missing_ok=True)
        job["finished_at"] = datetime.now(timezone.utc).isoformat()


def _run_install_job_guarded(job: dict) -> None:
    try:
        _run_install_job(job)
    finally:
        install_lock.release()


def _uninstall_module(name: str) -> dict | None:
    registry = load_registry()
    entry = registry.get("modules", {}).get(name)
    if entry is None:
        return None

    program_names = _entry_program_names(entry)
    if shutil.which("supervisorctl"):
        for pname in program_names:
            try:
                _supervisorctl("stop", pname)
            except (subprocess.TimeoutExpired, OSError):
                pass  # best-effort stop

    conf_path = Path(
        entry.get("conf_file")
        or Path(cfg["supervisor_conf_d"]) / f"module-{name}.conf"
    )
    conf_path.unlink(missing_ok=True)
    if shutil.which("supervisorctl"):
        for args in (("reread",), ("update",)):
            try:
                _supervisorctl(*args)
            except (subprocess.TimeoutExpired, OSError):
                pass  # best-effort apply

    for artifact in entry.get("artifacts", []):
        Path(artifact).unlink(missing_ok=True)
    shutil.rmtree(Path(cfg["packages_dir"]) / name, ignore_errors=True)

    del registry["modules"][name]
    save_registry(registry)
    return entry


# ── Module API ────────────────────────────────────────────────────────────────

@app.route("/api/modules")
def api_modules_list():
    registry = load_registry()
    statuses = supervisor_statuses()
    modules = []
    for name, entry in sorted(registry.get("modules", {}).items()):
        m = entry["manifest"]
        copies_by_prog = entry.get("copies") or {}

        def _copy_info(p: dict, copy: dict) -> dict:
            cname = _copy_program_name(p["name"], copy["id"])
            return {
                "id": copy["id"],
                "value": copy.get("value"),
                "args": copy.get("args", {}),
                "sockets": copy.get("sockets", []),
                "recordings_subdir": _copy_recordings_subdir(m, p, copy["id"]),
                "created_at": copy.get("created_at"),
                # The copy's supervisor program (<program>-<cid>)
                "name": cname,
                "status": statuses.get(cname, {}).get("status", "UNKNOWN"),
                "status_detail": statuses.get(cname, {}).get("description", ""),
            }

        modules.append({
            "name": name,
            "version": m.get("version"),
            "description": m.get("description"),
            "author": m.get("author"),
            "repo_url": entry.get("repo_url"),
            "installed_at": entry.get("installed_at"),
            "recordings_subdir": m.get("recordings_subdir"),
            "ui": m.get("ui", []),
            "arguments": m.get("arguments", []),
            "sockets": m.get("sockets", []),
            "programs": [
                {
                    "name": p["name"],
                    "status": statuses.get(p["name"], {}).get("status", "UNKNOWN"),
                    "status_detail": statuses.get(p["name"], {}).get("description", ""),
                    # Supervisor settings (editable via the args form)
                    "autostart": p.get("autostart", True),
                    "autorestart": p.get("autorestart", True),
                    "startretries": int(p.get("startretries", 10000)),
                    "priority": int(p.get("priority", 10)),
                    # Per-program instancing: spec (or None) + live copies
                    "instance": p.get("instance"),
                    "copies": [
                        _copy_info(p, c)
                        for c in (copies_by_prog.get(p["name"]) or {}).values()
                    ],
                }
                for p in m.get("programs", [])
            ],
        })
    return jsonify({"modules": modules})


@app.route("/api/modules/<name>")
def api_modules_detail(name):
    entry = load_registry().get("modules", {}).get(name)
    if entry is None:
        return jsonify({"error": f"module not installed: {name}"}), 404
    return jsonify(entry)


_REPO_URL_RE = re.compile(r"^(https?://|git@|file://).+")

# Module zips are source trees — 100 MB is generous.
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024


@app.errorhandler(413)
def upload_too_large(_):
    return jsonify({"error": "uploaded zip is too large (max 100 MB)"}), 413


def _new_install_job(*, source_type: str, repo_url: str,
                     ref: str | None = None, zip_path: str | None = None) -> dict:
    """Register a new install job (does not start it — see _launch_install_job).
    The caller must hold install_lock; the job wrapper releases it."""
    job = {
        "id": uuid.uuid4().hex[:12],
        "status": "pending",
        "source_type": source_type,
        "repo_url": repo_url,
        "ref": ref,
        "zip_path": zip_path,
        "module": None,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "finished_at": None,
        "error": None,
        "warnings": [],
        "log": [],
    }
    with module_jobs_lock:
        module_jobs[job["id"]] = job
    return job


def _launch_install_job(job: dict) -> None:
    threading.Thread(target=_run_install_job_guarded, args=(job,), daemon=True).start()


def _install_local_module(path: str | Path) -> dict:
    """Synchronous install of a local module directory. Used by install.sh for
    built-in default modules. Returns the finished job dict."""
    local_path = Path(path).resolve()
    install_lock.acquire()
    try:
        job = _new_install_job(source_type="local", repo_url=str(local_path))
        _run_install_job(job)
        return job
    finally:
        install_lock.release()


@app.route("/api/modules/install", methods=["POST"])
def api_modules_install():
    data = request.get_json() or {}
    repo_url = (data.get("repo_url") or "").strip()
    if not repo_url:
        return jsonify({"error": "repo_url is required"}), 400
    if not _REPO_URL_RE.match(repo_url):
        return jsonify({
            "error": "repo_url must start with https://, git@ or file://"
        }), 400
    ref = (data.get("ref") or "").strip() or None

    if not install_lock.acquire(blocking=False):
        return jsonify({"error": "another module install is already running"}), 409

    job = _new_install_job(source_type="git", repo_url=repo_url, ref=ref)
    _launch_install_job(job)
    return jsonify({"job_id": job["id"], "status": "pending"}), 202


@app.route("/api/modules/install-upload", methods=["POST"])
def api_modules_install_upload():
    """Install a module from an uploaded zip file (multipart field 'file').

    The zip must contain eventide-module.json at its root or inside a single
    top-level folder (as GitHub's "Download ZIP" produces).  From there the
    install follows the same pipeline as a git clone.
    """
    upload = request.files.get("file")
    if upload is None or not (upload.filename or "").strip():
        return jsonify({"error": "no file uploaded (multipart field 'file')"}), 400
    filename = Path(upload.filename).name  # strip any client-side path
    if not filename.lower().endswith(".zip"):
        return jsonify({"error": "uploaded file must be a .zip"}), 400
    if not install_lock.acquire(blocking=False):
        return jsonify({"error": "another module install is already running"}), 409

    job = _new_install_job(source_type="zip", repo_url=f"zip://{filename}")
    uploads_dir = Path(cfg["packages_dir"]) / ".uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    zip_path = uploads_dir / f"{job['id']}.zip"
    try:
        upload.save(zip_path)
    except OSError as exc:
        with module_jobs_lock:
            module_jobs.pop(job["id"], None)
        install_lock.release()
        return jsonify({"error": f"failed to store upload: {exc}"}), 500

    job["zip_path"] = str(zip_path)
    _launch_install_job(job)
    return jsonify({"job_id": job["id"], "status": "pending"}), 202


@app.route("/api/modules/jobs/<job_id>")
def api_modules_job(job_id):
    job = module_jobs.get(job_id)
    if job is None:
        return jsonify({"error": f"unknown job id: {job_id}"}), 404
    return jsonify(_job_snapshot(job))


@app.route("/api/modules/<name>/uninstall", methods=["POST"])
def api_modules_uninstall(name):
    with install_lock:  # wait for any running install to finish
        entry = _uninstall_module(name)
    if entry is None:
        return jsonify({"error": f"module not installed: {name}"}), 404
    return jsonify({"ok": True, "removed": name})


def _coerce_arg_updates(manifest: dict, new_args: dict) -> tuple[dict, list[str]]:
    """Type-check argument values against the manifest's declared arguments.
    Returns (updates, errors) — updates are safe to apply when errors is empty."""
    declared = {a["name"]: a for a in manifest.get("arguments", [])}
    updates: dict = {}
    errors: list[str] = []
    for key, value in new_args.items():
        arg = declared.get(key)
        if arg is None:
            errors.append(f"unknown argument: '{key}'")
            continue
        atype = arg.get("type")
        try:
            if atype == "int":
                if isinstance(value, bool):
                    raise ValueError
                value = int(str(value).strip())
            elif atype == "float":
                if isinstance(value, bool):
                    raise ValueError
                value = float(str(value).strip())
            else:
                value = str(value)
        except (TypeError, ValueError):
            errors.append(f"argument '{key}' must be of type {atype}")
            continue
        # Values land verbatim in an ini-style supervisor conf — a newline
        # would inject extra directives, so reject it outright.
        if isinstance(value, str) and ("\n" in value or "\r" in value):
            errors.append(f"argument '{key}' must be a single line")
            continue
        updates[key] = value
    return updates, errors


def _coerce_prog_updates(manifest: dict, new_progs: dict) -> tuple[dict, list[str]]:
    """Validate per-program supervisor settings (autostart, autorestart,
    startretries, priority).  Returns (updates by program name, errors)."""
    prog_by_name = {p["name"]: p for p in manifest.get("programs", [])}
    prog_updates: dict[str, dict] = {}
    errors: list[str] = []
    for pname, params in new_progs.items():
        prog = prog_by_name.get(pname)
        if prog is None:
            errors.append(f"unknown program: '{pname}'")
            continue
        if not isinstance(params, dict):
            errors.append(f"program '{pname}' settings must be an object")
            continue
        clean: dict = {}
        for key, value in params.items():
            if key in ("autostart", "autorestart"):
                if not isinstance(value, bool):
                    errors.append(f"program '{pname}' {key} must be a boolean")
                    continue
                clean[key] = value
            elif key in ("startretries", "priority"):
                try:
                    if isinstance(value, bool):
                        raise ValueError
                    iv = int(str(value).strip())
                    if iv < 0:
                        raise ValueError
                    clean[key] = iv
                except (TypeError, ValueError):
                    errors.append(
                        f"program '{pname}' {key} must be a non-negative integer"
                    )
            else:
                errors.append(f"program '{pname}' unknown setting '{key}'")
        prog_updates[pname] = clean
    return prog_updates, errors


def _apply_prog_updates(manifest: dict, prog_updates: dict) -> None:
    prog_by_name = {p["name"]: p for p in manifest.get("programs", [])}
    for pname, clean in prog_updates.items():
        if pname in prog_by_name:
            prog_by_name[pname].update(clean)


def _supervisor_reread_update() -> str | None:
    """supervisorctl reread && update; an error message on failure, None on
    success or when supervisorctl is unavailable (caller decides whether the
    latter deserves a warning)."""
    if not shutil.which("supervisorctl"):
        return None
    for sargs in (("reread",), ("update",)):
        rc, out = _supervisorctl(*sargs)
        if rc != 0:
            return f"supervisorctl {' '.join(sargs)} failed: {out}"
    return None


@app.route("/api/modules/<name>/args", methods=["POST"])
def api_modules_args(name):
    """Update a module's argument values and reload its supervisor config.

    The new values become the stored defaults in the registry manifest, the
    module's conf.d file is re-rendered from them (including every copy of
    its copyable programs), and supervisor is told to reread/update — which
    restarts any running programs whose command line changed.  An optional
    "programs" object updates supervisor settings (autostart, autorestart,
    startretries, priority) per program the same way; copies share their
    base program's settings.  Per-copy argument overrides go through
    /api/modules/<name>/programs/<prog>/copies/<cid>/args.
    """
    registry = load_registry()
    entry = registry.get("modules", {}).get(name)
    if entry is None:
        return jsonify({"error": f"module not installed: {name}"}), 404
    manifest = entry["manifest"]
    data = request.get_json() or {}
    new_args = data.get("args")
    if not isinstance(new_args, dict):
        return jsonify({
            "error": "args must be an object mapping argument name → value"
        }), 400
    new_progs = data.get("programs", {})
    if not isinstance(new_progs, dict):
        return jsonify({
            "error": "programs must be an object mapping program name → settings"
        }), 400

    updates, errors = _coerce_arg_updates(manifest, new_args)
    prog_updates, prog_errors = _coerce_prog_updates(manifest, new_progs)
    errors += prog_errors
    if errors:
        return jsonify({"error": "; ".join(errors)}), 400

    _apply_prog_updates(manifest, prog_updates)
    for arg in manifest.get("arguments", []):
        if arg["name"] in updates:
            arg["default"] = updates[arg["name"]]

    try:
        _render_module_conf(name, entry)
    except OSError as exc:
        return jsonify({"error": f"failed to write conf file: {exc}"}), 500
    save_registry(registry)

    err = _supervisor_reread_update()
    if err:
        return jsonify({"error": err}), 500
    resp = {"ok": True, "arguments": manifest.get("arguments", [])}
    if not shutil.which("supervisorctl"):
        resp["warning"] = ("supervisorctl not found — config written but "
                           "supervisor not reloaded")
    return jsonify(resp)


# ── Program copies API (per-program instancing) ───────────────────────────────

def _copyable_program(entry: dict, pname: str):
    """(program, error_response) — the named program of a module, when it is
    declared copyable; otherwise a ready-made error response."""
    manifest = entry["manifest"]
    prog = next(
        (p for p in manifest.get("programs", [])
         if isinstance(p, dict) and p.get("name") == pname),
        None,
    )
    if prog is None:
        return None, (jsonify({
            "error": f"no such program: {pname}"
        }), 404)
    if not prog.get("instance"):
        return None, (jsonify({
            "error": f"program '{pname}' is not copyable (its manifest entry "
                     "declares no 'instance' key)"
        }), 400)
    return prog, None


@app.route("/api/modules/<name>/programs/<pname>/copies", methods=["POST"])
def api_copies_create(name, pname):
    """Create (and start) a copy of a copyable program.

    Body: {"value": "/dev/ttyS2", "args": {...}?} — value is the copy
    identifier substituted into the program's instance argument (and
    slugified into the copy id); args optionally overrides other argument
    defaults for this copy only.  Per-copy TCP ports are allocated and unix
    paths generated now; the module conf is re-rendered with the copy added.
    """
    data = request.get_json() or {}
    if "value" not in data:
        return jsonify({"error": "value is required"}), 400
    value = data.get("value")
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        return jsonify({"error": "value must be a string or integer"}), 400
    if isinstance(value, str) and (not value.strip() or "\n" in value or "\r" in value):
        return jsonify({"error": "value must be a non-empty single line"}), 400
    extra_args = data.get("args", {})
    if not isinstance(extra_args, dict):
        return jsonify({
            "error": "args must be an object mapping argument name → value"
        }), 400

    with install_lock:  # serialize with installs and other copy changes
        registry = load_registry()
        entry = registry.get("modules", {}).get(name)
        if entry is None:
            return jsonify({"error": f"module not installed: {name}"}), 404
        manifest = entry["manifest"]
        prog, err_resp = _copyable_program(entry, pname)
        if err_resp is not None:
            return err_resp
        spec = prog["instance"]
        ia = spec.get("argument")
        coerced, errors = _coerce_arg_updates(manifest, {**extra_args, ia: value})
        if errors:
            return jsonify({"error": "; ".join(errors)}), 400
        value = coerced[ia]
        arg_updates = {k: v for k, v in coerced.items() if k != ia}
        try:
            copy = _build_copy(
                manifest, name, prog, registry, value, arg_updates, None
            )
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 400

        rec_sub = _copy_recordings_subdir(manifest, prog, copy["id"])
        if rec_sub:
            try:
                (Path(current_recordings_dir()) / rec_sub).mkdir(
                    parents=True, exist_ok=True
                )
            except OSError as exc:
                return jsonify({
                    "error": f"failed to create recordings dir {rec_sub}: {exc}"
                }), 500
        entry.setdefault("copies", {}).setdefault(pname, {})[copy["id"]] = copy
        try:
            _render_module_conf(name, entry)
        except OSError as exc:
            entry["copies"][pname].pop(copy["id"], None)
            return jsonify({"error": f"failed to write conf file: {exc}"}), 500
        save_registry(registry)
        err = _supervisor_reread_update()
        if err:
            return jsonify({"error": err}), 500
    resp = {"ok": True, "copy": copy,
            "name": _copy_program_name(pname, copy["id"])}
    if not shutil.which("supervisorctl"):
        resp["warning"] = ("supervisorctl not found — config written but "
                           "supervisor not reloaded")
    return jsonify(resp), 201


@app.route("/api/modules/<name>/programs/<pname>/copies/<cid>", methods=["DELETE"])
def api_copies_delete(name, pname, cid):
    """Stop and remove a copy of a program: its supervisor program stops, the
    module conf is re-rendered without it, and supervisor is reloaded.  The
    base program is unaffected."""
    with install_lock:
        registry = load_registry()
        entry = registry.get("modules", {}).get(name)
        if entry is None:
            return jsonify({"error": f"module not installed: {name}"}), 404
        copies = (entry.get("copies") or {}).get(pname) or {}
        copy = copies.get(cid)
        if copy is None:
            return jsonify({
                "error": f"no such copy: {name}/{pname}/{cid}"
            }), 404

        if shutil.which("supervisorctl"):
            try:
                _supervisorctl("stop", _copy_program_name(pname, cid))
            except (subprocess.TimeoutExpired, OSError):
                pass  # best-effort stop
        del copies[cid]
        try:
            _render_module_conf(name, entry)
        except OSError as exc:
            return jsonify({"error": f"failed to write conf file: {exc}"}), 500
        save_registry(registry)
        err = _supervisor_reread_update()
    resp = {"ok": True, "removed": f"{name}/{pname}/{cid}"}
    if err:
        resp["warning"] = err
    return jsonify(resp)


@app.route("/api/modules/<name>/programs/<pname>/copies/<cid>/args", methods=["POST"])
def api_copy_args(name, pname, cid):
    """Update one copy's argument values and reload the supervisor config.

    Body: {"args": {...}}.  The copy's instance argument is pinned (remove
    and re-add the copy to change it).  Supervisor settings are not
    per-copy — they are shared with the base program and edited via
    /api/modules/<name>/args.
    """
    with install_lock:
        registry = load_registry()
        entry = registry.get("modules", {}).get(name)
        if entry is None:
            return jsonify({"error": f"module not installed: {name}"}), 404
        manifest = entry["manifest"]
        copies = (entry.get("copies") or {}).get(pname) or {}
        copy = copies.get(cid)
        if copy is None:
            return jsonify({
                "error": f"no such copy: {name}/{pname}/{cid}"
            }), 404
        data = request.get_json() or {}
        new_args = data.get("args")
        if not isinstance(new_args, dict):
            return jsonify({
                "error": "args must be an object mapping argument name → value"
            }), 400

        prog, err_resp = _copyable_program(entry, pname)
        if err_resp is not None:
            return err_resp
        spec = prog["instance"]
        updates, errors = _coerce_arg_updates(manifest, new_args)
        if spec.get("argument") in updates and (
            updates[spec["argument"]] != copy.get("value")
        ):
            errors.append(
                f"argument '{spec['argument']}' identifies this copy — "
                "remove and re-add the copy to change it"
            )
        if errors:
            return jsonify({"error": "; ".join(errors)}), 400

        copy.setdefault("args", {}).update(updates)
        copy["args"][spec["argument"]] = copy.get("value")  # pinned
        try:
            _render_module_conf(name, entry)
        except OSError as exc:
            return jsonify({"error": f"failed to write conf file: {exc}"}), 500
        save_registry(registry)
        err = _supervisor_reread_update()
        if err:
            return jsonify({"error": err}), 500
    resp = {"ok": True, "args": copy.get("args", {})}
    if not shutil.which("supervisorctl"):
        resp["warning"] = ("supervisorctl not found — config written but "
                           "supervisor not reloaded")
    return jsonify(resp)

# ── SSH deploy key ────────────────────────────────────────────────────────────
# Private GitHub repos are cloned over SSH (see _clone_repo's HTTPS→SSH
# fallback).  These endpoints manage a single passphrase-less ed25519 keypair
# for the user this service runs as; the public key is displayed in the UI so
# the operator can add it to GitHub as a deploy key or account SSH key.
# github.com's host key is pinned into known_hosts on generation so the first
# SSH clone doesn't die on host-key verification.

_SSH_DIR = Path(os.environ.get("EVENTIDE_SSH_DIR", str(Path.home() / ".ssh")))
_SSH_KEY_PATH = _SSH_DIR / "id_ed25519"
_SSH_PUB_PATH = Path(str(_SSH_KEY_PATH) + ".pub")


def _ssh_key_info() -> dict:
    info = {
        "exists": False,
        "public_key": None,
        "fingerprint": None,
        "path": str(_SSH_KEY_PATH),
    }
    if not _SSH_PUB_PATH.exists():
        return info
    try:
        info["public_key"] = _SSH_PUB_PATH.read_text().strip()
    except OSError:
        return info
    info["exists"] = True
    try:
        proc = subprocess.run(
            ["ssh-keygen", "-lf", str(_SSH_PUB_PATH)],
            capture_output=True, text=True, timeout=10,
        )
        if proc.returncode == 0:
            parts = proc.stdout.split()
            if len(parts) >= 2:
                info["fingerprint"] = parts[1]
    except (subprocess.TimeoutExpired, OSError):
        pass  # fingerprint is cosmetic — the key itself is what matters
    return info


@app.route("/api/ssh-key")
def api_ssh_key_get():
    return jsonify(_ssh_key_info())


@app.route("/api/ssh-key/generate", methods=["POST"])
def api_ssh_key_generate():
    data = request.get_json(silent=True) or {}
    if _SSH_PUB_PATH.exists() and not data.get("force"):
        return jsonify({
            "error": "an SSH key already exists (resubmit with force to overwrite)",
            **_ssh_key_info(),
        }), 409
    try:
        _SSH_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(_SSH_DIR, 0o700)
        _SSH_KEY_PATH.unlink(missing_ok=True)
        _SSH_PUB_PATH.unlink(missing_ok=True)
        proc = subprocess.run(
            [
                "ssh-keygen", "-t", "ed25519", "-N", "",
                "-C", f"eventide-{socket.gethostname()}",
                "-f", str(_SSH_KEY_PATH),
            ],
            capture_output=True, text=True, timeout=30,
        )
        if proc.returncode != 0:
            return jsonify({"error": f"ssh-keygen failed: {proc.stderr.strip()}"}), 500
        os.chmod(_SSH_KEY_PATH, 0o600)
    except FileNotFoundError:
        return jsonify({"error": "ssh-keygen not found on this device"}), 500
    except (subprocess.TimeoutExpired, OSError) as exc:
        return jsonify({"error": f"key generation failed: {exc}"}), 500

    # Pin github.com's host key so the first SSH clone doesn't prompt/fail on
    # host verification.  Best-effort: if the device is offline the key still
    # generates, we just warn.
    warning = None
    try:
        scan = subprocess.run(
            ["ssh-keyscan", "github.com"],
            capture_output=True, text=True, timeout=20,
        )
        entries = scan.stdout.strip()
        if entries:
            known_hosts = _SSH_DIR / "known_hosts"
            existing = known_hosts.read_text() if known_hosts.exists() else ""
            if "github.com" not in existing:
                with known_hosts.open("a") as fh:
                    fh.write(entries + "\n")
                os.chmod(known_hosts, 0o600)
        else:
            warning = ("ssh-keyscan github.com returned nothing — "
                       "first SSH clone may fail host verification")
    except (subprocess.TimeoutExpired, OSError):
        warning = ("ssh-keyscan unavailable — "
                   "first SSH clone may fail host verification")

    resp = _ssh_key_info()
    if warning:
        resp["warning"] = warning
    return jsonify(resp)

# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    global _SUPERVISOR_RPC_URL
    parser = argparse.ArgumentParser(description="Eventide Backend — API Server")
    parser.add_argument("--recordings-dir",        default="/usr/local/eventide/recordings",
                        help="Root recordings directory (sub-dirs: evk/, picam/, ircam/)")
    parser.add_argument("--viewfinder-bin",        default="./target/release/viewfinder")
    parser.add_argument("--live-events-socket",    default="/tmp/evk4_events.sock")
    parser.add_argument("--live-port",             type=int, default=8081,
                        help="Port the legacy built-in live viewfinder binds to")
    parser.add_argument("--supervisor-rpc-url",    default=_SUPERVISOR_RPC_URL,
                        help="URL of supervisord's XML-RPC endpoint "
                             "(default: http://127.0.0.1:9001/RPC2)")
    parser.add_argument("--modules-registry",      default="/usr/local/eventide/modules.json",
                        help="Path to the installed-modules registry JSON file")
    parser.add_argument("--packages-dir",          default="/usr/local/eventide/packages",
                        help="Directory where module repositories are cloned")
    parser.add_argument("--supervisor-conf-d",     default="/etc/supervisor/conf.d",
                        help="Directory where per-module supervisor configs are written")
    parser.add_argument("--port-pool",             default="8100-8199",
                        help="Range of TCP ports allocated to module sockets that "
                             "don't request an explicit port (start-end)")
    parser.add_argument("--host",                  default="0.0.0.0")
    parser.add_argument("--port",                  type=int, default=5000)
    parser.add_argument("--html-file",             default=str(Path(__file__).resolve().with_name("dashboard.html")),
                        help="Path to the dashboard HTML file served at / "
                             "(default: dashboard.html alongside this script)")
    parser.add_argument("--kiosk-html-file",       default=str(Path(__file__).resolve().with_name("kiosk.html")),
                        help="Path to the touchscreen kiosk HTML file served at /kiosk "
                             "(default: kiosk.html alongside this script)")
    parser.add_argument("--settings-file",         default="/usr/local/eventide/data/settings.json",
                        help="Path to persisted system settings JSON")
    parser.add_argument("--install-local",         default=None, metavar="PATH",
                        help="Install a module from a local directory and exit")
    args = parser.parse_args()

    cfg.update(vars(args))

    # Allow CLI override of the supervisor URL module-level variable.
    _SUPERVISOR_RPC_URL = args.supervisor_rpc_url

    Path(args.packages_dir).mkdir(parents=True, exist_ok=True)

    # Load persisted system settings.
    global _settings
    _settings = load_settings()

    # The watchdog MCU has no flash/EEPROM — a real power loss resets it to
    # firmware defaults. Re-push the Pi's saved config every startup so that
    # case self-heals instead of silently running on stale MCU defaults.
    wd_warning = _push_watchdog_config_to_mcu()
    if wd_warning:
        print(f"[backend] WARNING: {wd_warning}")

    if args.install_local:
        job = _install_local_module(args.install_local)
        if job.get("status") == "done":
            print(f"[install-local] module '{job['module']}' installed")
            for line in job.get("log", []):
                print(f"[install-local] {line}")
            sys.exit(0)
        else:
            print(f"[install-local] failed: {job.get('error')}")
            for line in job.get("log", []):
                print(f"[install-local] {line}")
            sys.exit(1)

    print(f"[backend]  Recordings dir:    {args.recordings_dir}")
    print(f"[backend]  Viewfinder binary: {args.viewfinder_bin}")
    print(f"[backend]  Live VF port:      {args.live_port}  (legacy built-in viewfinder)")
    print(f"[backend]  Supervisor RPC:    {_SUPERVISOR_RPC_URL}  (proxied at /supervisor/)")
    print(f"[backend]  Modules registry:  {args.modules_registry}")
    print(f"[backend]  Packages dir:      {args.packages_dir}")
    print(f"[backend]  Supervisor conf.d: {args.supervisor_conf_d}")
    print(f"[backend]  Module port pool:  {args.port_pool}")
    print(f"[backend]  CORS origin:       {_ALLOWED_ORIGIN}")
    print(f"[backend]  Dashboard HTML:    {args.html_file}  (served at /)")
    print(f"[backend]  Kiosk HTML:        {args.kiosk_html_file}  (served at /kiosk)")
    print(f"[backend]  Tile proxy:        /tiles/<z>/<x>/<y>.png  →  {_OSM_BASE}")
    print(f"[backend]  API at:            http://{args.host}:{args.port}")

    # Auto-start live EVK viewfinder
    proc, err = start_viewfinder("live", vf_configs["live"])
    if err:
        print(f"[backend] WARNING: could not auto-start live viewfinder: {err}")
    else:
        viewfinders["live"] = proc
        print("[backend] Auto-started live viewfinder.")

    threading.Thread(target=retention_sweep_loop, daemon=True).start()
    threading.Thread(target=camera_profile_loop, daemon=True).start()

    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()