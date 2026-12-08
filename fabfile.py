"""Env-driven Fabric deployment script for direct-evolution-together."""

from __future__ import annotations

import base64
import json
import os
import shlex
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from textwrap import dedent

from fabric import Connection, task

REPO_ROOT = Path(__file__).resolve().parent
NGINX_TEMPLATE = REPO_ROOT / "deploy" / "nginx.conf.tpl"
q = shlex.quote

SSH_OPTS = (
    "ssh",
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=15",
    "-o", "ServerAliveInterval=10",
    "-o", "ServerAliveCountMax=3",
    "-o", "ControlMaster=no",
    "-o", "ControlPath=none",
)

RSYNC_EXCLUDES = (
    ".git/",
    ".venv/",
    ".env",
    ".env.*",
    "ecosystem.config.*",
    "pm2*.config.*",
    "pm2*.json",
    "justfile",
    "uv.lock",
    "dist/",
    "build/",
    "__pycache__/",
    "*.pyc",
    "*.so",
    "*.sqlite3",
    "*.sqlite3-*",
    "media/",
    "nimcache/",
    "direct_evolution_together/nimble.paths",
)

ENV_PASSTHROUGH_PREFIXES = (
    "DET_CONFIG_FILE",
    "DET_LARGE_POP",
    "DET_MUJOCO_WASM_URL",
    "DET_CROWD_",
    "DET_EXECUTION_POLICY_",
    "DET_TASK_ENABLED_",
    "DET_MIN_POP_SIZE_",
    "DET_POP_SIZE_",
    "DET_MAX_POP_SIZE_",
    "DET_MIN_VOTES_",
    "DET_MAX_VOTES_",
    "DET_ELITE_FRAC_",
    "DET_BROOD_SIZE_",
    "DET_SIM_PHASE_",
    "DET_AUTO_EVOLVE_",
    "DET_HYPERPARAMS_",
    "DET_HP_",
    "DET_ALLOW_VIDEO_",
    "DET_NUM_ISLANDS",
    "DET_MIGRATION_",
    "DET_MIGRANT_",
    "DET_SHARD_",
    "DET_TARGET_RESEARCHERS_",
    "DET_MAX_HOT_ISLANDS",
    "DET_ISLAND_",
    "DET_LOBBY_GOAL_ISLANDS",
)

_REMOTE_PATH_EXPORT = dedent("""
    for _nd in "$HOME"/.nvm/versions/node/*/bin "$HOME"/.volta/bin "$HOME"/.npm-global/bin "$HOME"/.local/share/pnpm; do
      if [ -d "$_nd" ]; then PATH="$_nd:$PATH"; fi
    done
    export PATH="$HOME/.local/bin:$HOME/.nimble/bin:/usr/local/bin:$PATH"
""").strip()

_WRITE_IF_CHANGED_FN = dedent("""
    write_if_changed() {
      local target="$1" mode="$2" b64="$3" tmp
      tmp=$(mktemp)
      printf '%s' "$b64" | base64 -d > "$tmp"
      if [ -f "$target" ] && cmp -s "$tmp" "$target"; then
        rm -f "$tmp"
        [ -n "$mode" ] && chmod "$mode" "$target"
        return 1
      fi
      mkdir -p "$(dirname "$target")"
      mv "$tmp" "$target"
      [ -n "$mode" ] && chmod "$mode" "$target"
      return 0
    }
""").strip()

_NIM_BUILD_PY = dedent("""
    import pathlib, sys, threading, time
    so_out = pathlib.Path(sys.argv[1])
    done = threading.Event()
    t0 = time.monotonic()
    def _ticker():
        while not done.wait(10.0):
            print(f"nim: still compiling ({int(time.monotonic() - t0)}s)...", flush=True)
    t = threading.Thread(target=_ticker, daemon=True)
    t.start()
    try:
        from direct_evolution_together import mummy_ws
        assert hasattr(mummy_ws, "start_server"), "mummy_ws missing start_server"
        so_path = str(mummy_ws.__file__)
    finally:
        done.set()
        t.join(timeout=1.0)
    so_out.write_text(so_path, encoding="utf-8")
    print(f"nim: ready in {time.monotonic() - t0:.1f}s ({so_path})", flush=True)
""").strip()

_NGINX_PATCH_PY = dedent("""
    import pathlib, re, sys
    path, snippet, app = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    text = path.read_text()
    begin_mark, end_mark = f"# BEGIN {app}", f"# END {app}"
    block = f"\\t{begin_mark}\\n\\tinclude {snippet};\\n\\t{end_mark}"
    pattern = re.compile(rf"[ \\t]*{re.escape(begin_mark)}.*?{re.escape(end_mark)}", re.DOTALL)
    if pattern.search(text):
        new_text = pattern.sub(block, text)
    else:
        loc = re.search(r"^([ \\t]*)location\\s+/\\s*\\{", text, re.MULTILINE)
        if not loc:
            raise SystemExit("Could not find location / { block in nginx vhost")
        new_text = text[:loc.start()] + block + "\\n\\n" + text[loc.start():]
    if new_text != text:
        path.write_text(new_text)
        sys.exit(10)
""").strip()


# ---------------------------------------------------------------------------
# Environment & config
# ---------------------------------------------------------------------------

def _load_dotenv() -> None:
    env_path = REPO_ROOT / ".env"
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, val = (p.strip() for p in line.split("=", 1))
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        if key:
            os.environ.setdefault(key, val)


def _env(*names: str, default: str = "") -> str:
    for name in names:
        val = os.getenv(name, "").strip()
        if val:
            return val
    return default


def _require_env(*names: str) -> str:
    val = _env(*names)
    if not val:
        joined = " (or ".join(names) + (")" * (len(names) - 1))
        raise SystemExit(f"Missing required environment variable: {joined}")
    return val


@dataclass(frozen=True)
class DeployConfig:
    host: str
    user: str | None
    app_name: str
    deploy_dir: str
    domain: str
    subpath: str
    http_port: int
    ws_port: int
    uvicorn_workers: int
    python_version: str
    cuda_visible_devices: str
    nginx_vhost_file: str
    secret_key: str
    admin_password: str
    allowed_hosts: str
    csrf_trusted_origins: str
    pop_size: int
    min_votes: str
    max_votes: int
    mut_sigma: str
    elite_frac: str
    crossover_rate: str
    brood_size: int = 1
    process_manager: str = "pm2"

    @classmethod
    def from_env(cls) -> "DeployConfig":
        _load_dotenv()
        app_name = _env("DEPLOY_APP_NAME", default="direct-evolution-together")
        domain = _require_env("DEPLOY_DOMAIN")
        raw_subpath = _env("DEPLOY_SUBPATH", "DET_SUBPATH", default=f"/{app_name}").strip("/")
        process_manager = _env("DEPLOY_PROCESS_MANAGER", default="pm2").lower()
        if process_manager not in ("pm2", "systemd"):
            raise SystemExit(f"Invalid DEPLOY_PROCESS_MANAGER={process_manager!r}; expected 'pm2' or 'systemd'")

        default_hosts = ",".join(dict.fromkeys(domain.split() + ["127.0.0.1", "localhost"]))
        default_origins = ",".join(f"https://{h}" for h in domain.split() if h)

        return cls(
            host=_require_env("DEPLOY_HOST"),
            user=_env("DEPLOY_USER") or None,
            app_name=app_name,
            deploy_dir=_env("DEPLOY_DIR", default=f"/var/www/{app_name}").rstrip("/"),
            domain=domain,
            subpath=f"/{raw_subpath}" if raw_subpath else "",
            http_port=int(_env("DEPLOY_HTTP_PORT", "DET_HTTP_PORT", default="8000")),
            ws_port=int(_env("DEPLOY_WS_PORT", "MUMMY_WS_PORT", default="8001")),
            uvicorn_workers=max(1, int(_env("DEPLOY_UVICORN_WORKERS", default="2"))),
            python_version=_env("DEPLOY_PYTHON_VERSION", default="3.11"),
            cuda_visible_devices=_env("DEPLOY_CUDA_VISIBLE_DEVICES"),
            nginx_vhost_file=_env("NGINX_VHOST_FILE"),
            secret_key=_require_env("DEPLOY_SECRET_KEY", "DJANGO_SECRET_KEY"),
            admin_password=_require_env("DEPLOY_ADMIN_PASSWORD", "DET_ADMIN_PASSWORD"),
            allowed_hosts=_env("DEPLOY_ALLOWED_HOSTS", "DJANGO_ALLOWED_HOSTS", default=default_hosts),
            csrf_trusted_origins=_env("DEPLOY_CSRF_TRUSTED_ORIGINS", "DJANGO_CSRF_TRUSTED_ORIGINS", default=default_origins),
            pop_size=int(_env("MUMMY_POP_SIZE", default="30")),
            min_votes=_env("MUMMY_MIN_VOTES", default="20"),
            max_votes=int(_env("MUMMY_MAX_VOTES", default="20")),
            mut_sigma=_env("MUMMY_MUT_SIGMA", default="0.30"),
            elite_frac=_env("MUMMY_ELITE_FRAC", default="0.20"),
            crossover_rate=_env("MUMMY_CROSSOVER_RATE", default="0.75"),
            brood_size=max(1, min(8, int(_env("MUMMY_BROOD_SIZE", default="1")))),
            process_manager=process_manager,
        )

    @property
    def src_dir(self) -> str:
        return f"{self.deploy_dir}/src"

    @property
    def data_dir(self) -> str:
        return f"{self.deploy_dir}/data"

    @property
    def media_dir(self) -> str:
        return f"{self.data_dir}/media"

    @property
    def assets_dir(self) -> str:
        return f"{self.deploy_dir}/assets"

    @property
    def run_dir(self) -> str:
        return f"{self.deploy_dir}/run"

    @property
    def env_file(self) -> str:
        return f"{self.deploy_dir}/.env"

    @property
    def ecosystem_file(self) -> str:
        return f"{self.deploy_dir}/ecosystem.config.cjs"

    @property
    def nginx_conf(self) -> str:
        return f"{self.deploy_dir}/nginx.conf"

    @property
    def ws_service(self) -> str:
        return f"{self.app_name}-ws"

    @property
    def uvicorn_service(self) -> str:
        return f"{self.app_name}-uvicorn"

    @property
    def py_tag(self) -> str:
        return self.python_version.replace(".", "")

    @contextmanager
    def connection(self):
        conn = Connection(
            host=self.host,
            user=self.user,
            connect_kwargs={"timeout": 20, "banner_timeout": 20, "auth_timeout": 20},
        )
        conn.open()
        try:
            transport = conn.client.get_transport()
            if transport is not None:
                transport.set_keepalive(15)
            yield conn
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# Config renderers
# ---------------------------------------------------------------------------

def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def _runtime_env(cfg: DeployConfig) -> dict[str, str]:
    env: dict[str, str] = {
        "DJANGO_SECRET_KEY": cfg.secret_key,
        "DJANGO_DEBUG": "0",
        "DJANGO_ALLOWED_HOSTS": cfg.allowed_hosts,
        "DJANGO_CSRF_TRUSTED_ORIGINS": cfg.csrf_trusted_origins,
        "DET_DB_PATH": f"{cfg.data_dir}/db.sqlite3",
        "DET_MEDIA_DIR": cfg.media_dir,
        "DET_ASSETS_DIR": cfg.assets_dir,
        "DET_SUBPATH": cfg.subpath,
        "DET_WS_PROXY": "1" if cfg.subpath else "0",
        "MUMMY_WS_HOST": "127.0.0.1",
        "MUMMY_WS_PORT": str(cfg.ws_port),
        "DET_ADMIN_PASSWORD": cfg.admin_password,
        "CUDA_VISIBLE_DEVICES": cfg.cuda_visible_devices,
        "MUMMY_POP_SIZE": str(cfg.pop_size),
        **({"MUMMY_MIN_VOTES": cfg.min_votes} if cfg.min_votes else {}),
        "MUMMY_MAX_VOTES": str(cfg.max_votes),
        "MUMMY_MUT_SIGMA": cfg.mut_sigma,
        "MUMMY_ELITE_FRAC": cfg.elite_frac,
        "MUMMY_CROSSOVER_RATE": cfg.crossover_rate,
        "MUMMY_BROOD_SIZE": str(cfg.brood_size),
        "DET_LOBBY_GOAL_ISLANDS": _env("DET_LOBBY_GOAL_ISLANDS", default="Butterfly:4"),
        "DET_DJANGO_GZIP": _env("DET_DJANGO_GZIP", default="0"),
    }
    for key, val in sorted(os.environ.items()):
        if key.startswith(ENV_PASSTHROUGH_PREFIXES) and val.strip():
            env[key] = val.strip()
    return env


def _render_env_file(cfg: DeployConfig) -> str:
    return "\n".join(f"{k}={v}" for k, v in _runtime_env(cfg).items()) + "\n"


def _remote_bin_path(cfg: DeployConfig) -> str:
    home = f"/home/{cfg.user}" if cfg.user and cfg.user != "root" else "/root"
    parts = [f"{cfg.src_dir}/.venv/bin", f"{home}/.local/bin", f"{home}/.nimble/bin"]
    if home != "/root":
        parts.extend(["/root/.local/bin", "/root/.nimble/bin"])
    parts.extend(["/usr/local/bin", "/usr/bin", "/bin"])
    return ":".join(parts)


def _render_pm2_ecosystem(cfg: DeployConfig) -> str:
    app_env = {**_runtime_env(cfg), "PATH": _remote_bin_path(cfg), "PYTHONUNBUFFERED": "1"}
    common = {
        "cwd": cfg.src_dir,
        "interpreter": "none",
        "exec_mode": "fork",
        "instances": 1,
        "autorestart": True,
        "restart_delay": 2000,
        "kill_timeout": 5000,
        "env": app_env,
    }
    apps = [
        {
            **common,
            "name": cfg.ws_service,
            "script": f"{cfg.src_dir}/.venv/bin/python",
            "args": "-m direct_evolution_together.ws_server",
        },
        {
            **common,
            "name": cfg.uvicorn_service,
            "script": f"{cfg.src_dir}/.venv/bin/uvicorn",
            "args": (
                f"direct_evolution_together.asgi:application "
                f"--host 127.0.0.1 --port {cfg.http_port} "
                f"--workers {cfg.uvicorn_workers} --proxy-headers --forwarded-allow-ips=127.0.0.1"
            ),
        },
    ]
    return f"module.exports = {json.dumps({'apps': apps}, indent=2)};\n"


def _render_nginx_conf(cfg: DeployConfig) -> str:
    subpath = cfg.subpath
    redirect = f"location = {subpath} {{\n    return 301 $scheme://$http_host{subpath}/;\n}}\n\n" if subpath else ""
    locations = NGINX_TEMPLATE.read_text(encoding="utf-8")
    replacements = {
        "{{SUBPATH_REDIRECT_BLOCK}}": redirect,
        "{{SUBPATH}}": subpath,
        "{{HTTP_PORT}}": str(cfg.http_port),
        "{{WS_PORT}}": str(cfg.ws_port),
        "{{ASSETS_DIR}}": cfg.assets_dir,
        "{{MEDIA_DIR}}": cfg.media_dir,
        "{{HTTP_LOC_MOD}}": "^~ " if subpath else "",
        "{{FORWARDED_PREFIX_LINE}}": f"    proxy_set_header X-Forwarded-Prefix {subpath};\n" if subpath else "",
    }
    for token, value in replacements.items():
        locations = locations.replace(token, value)

    if cfg.nginx_vhost_file:
        return locations
    indented = "\n".join(f"    {line}" if line else "" for line in locations.splitlines())
    return f"server {{\n    listen 80;\n    listen [::]:80;\n    server_name {cfg.domain};\n\n{indented}\n}}\n"


def _render_systemd_units(cfg: DeployConfig) -> tuple[str, str]:
    path = f"{cfg.src_dir}/.venv/bin:/root/.local/bin:/root/.nimble/bin:/usr/local/bin:/usr/bin:/bin"
    ws_unit = dedent(f"""
        [Unit]
        Description={cfg.app_name} Nim Mummy WebSocket + CPU bridge
        After=network.target

        [Service]
        Type=simple
        WorkingDirectory={cfg.src_dir}
        EnvironmentFile={cfg.env_file}
        Environment=PATH={path}
        ExecStart={cfg.src_dir}/.venv/bin/python -m direct_evolution_together.ws_server
        Restart=always
        RestartSec=3

        [Install]
        WantedBy=multi-user.target
    """).lstrip()
    uvicorn_unit = dedent(f"""
        [Unit]
        Description={cfg.app_name} Uvicorn HTTP server
        After=network.target {cfg.ws_service}.service

        [Service]
        Type=simple
        WorkingDirectory={cfg.src_dir}
        EnvironmentFile={cfg.env_file}
        Environment=PATH={path}
        ExecStart={cfg.src_dir}/.venv/bin/uvicorn direct_evolution_together.asgi:application --host 127.0.0.1 --port {cfg.http_port} --workers {cfg.uvicorn_workers} --proxy-headers --forwarded-allow-ips=127.0.0.1
        Restart=always
        RestartSec=3

        [Install]
        WantedBy=multi-user.target
    """).lstrip()
    return ws_unit, uvicorn_unit


# ---------------------------------------------------------------------------
# Remote execution & step builders
# ---------------------------------------------------------------------------

def _sync_source(cfg: DeployConfig) -> None:
    target = f"{cfg.user}@{cfg.host}" if cfg.user else cfg.host
    mkdir_rsync = f"mkdir -p {q(cfg.src_dir)} {q(cfg.data_dir)} {q(cfg.media_dir)} {q(cfg.run_dir)} && rsync"
    cmd = [
        "rsync", "-az", "--timeout=120", "--delete",
        "--no-owner", "--no-group", "--omit-dir-times",
        f"--rsync-path={mkdir_rsync}",
        "-e", " ".join(SSH_OPTS),
        *(f"--exclude={pattern}" for pattern in RSYNC_EXCLUDES),
        f"{REPO_ROOT}/",
        f"{target}:{cfg.src_dir}/",
    ]
    subprocess.run(cmd, check=True, timeout=600)


def _run_remote(
    cfg: DeployConfig,
    *steps: str,
    timeout: int = 1800,
    lock: bool = True,
    with_write_helper: bool = False,
) -> None:
    parts = ["set -euo pipefail", _REMOTE_PATH_EXPORT]
    if lock:
        lock_file = q(f"{cfg.run_dir}/deploy.lock")
        info_file = q(f"{cfg.run_dir}/deploy.lock.info")
        parts.append(dedent(f"""
            mkdir -p {q(cfg.run_dir)}
            exec 9>>{lock_file}
            if ! flock -n 9; then
              _holder=$(cat {info_file} 2>/dev/null || true)
              echo "==> deploy: waiting for lock (${{_holder:-another deploy in progress}})"
              flock -w 300 9 || {{ echo "ERROR: timed out waiting for deploy lock" >&2; exit 1; }}
            fi
            printf 'pid=%s started=%s\\n' "$$" "$(date -u +%FT%TZ)" > {info_file}
            trap 'rm -f {info_file}' EXIT
        """).strip())
    if with_write_helper:
        parts.append(_WRITE_IF_CHANGED_FN)
    parts.extend(step for step in steps if step)

    b64 = _b64("\n".join(parts) + "\n")
    cmd = (
        "tmp=$(mktemp /tmp/det-deploy.XXXXXX.sh) && "
        "trap 'rm -f \"$tmp\"' EXIT && "
        f"printf '%s' {q(b64)} | base64 -d > \"$tmp\" && "
        "bash -e \"$tmp\" < /dev/null"
    )
    with cfg.connection() as conn:
        conn.run(cmd, timeout=timeout, in_stream=False)


def _step_dirs(cfg: DeployConfig) -> str:
    return (
        f"mkdir -p {q(cfg.src_dir)} {q(cfg.data_dir)} {q(cfg.media_dir)} {q(cfg.assets_dir)} {q(cfg.run_dir)} && "
        f"chmod 755 {q(cfg.deploy_dir)} {q(cfg.data_dir)} {q(cfg.media_dir)} {q(cfg.assets_dir)}"
    )


def _step_write_file(path: str, content: str, mode: str) -> str:
    return f"write_if_changed {q(path)} {mode} {q(_b64(content))} || true"


def _step_bootstrap(cfg: DeployConfig) -> str:
    return dedent(f"""
        echo "==> bootstrap: checking remote toolchain"
        missing=""
        for bin_pkg in sqlite3:sqlite3 gcc:gcc rsync:rsync curl:curl; do
          bin=${{bin_pkg%%:*}}; pkg=${{bin_pkg##*:}}
          command -v "$bin" >/dev/null 2>&1 || missing="$missing $pkg"
        done
        if [ -n "$missing" ]; then
          apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y $missing libsqlite3-dev
        fi
        command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
        uv python find {q(cfg.python_version)} >/dev/null 2>&1 || uv python install {q(cfg.python_version)}
        mummy_ok=0; for d in "$HOME"/.nimble/pkgs2/mummy-0.[45]*; do [ -d "$d" ] && mummy_ok=1 && break; done
        nimpy_ok=0; for d in "$HOME"/.nimble/pkgs2/nimpy-*; do [ -d "$d" ] && nimpy_ok=1 && break; done
        if [ "$mummy_ok" -eq 0 ] || [ "$nimpy_ok" -eq 0 ]; then
          nimble refresh -y && nimble install -y mummy nimpy
        fi
    """).strip()


def _step_deps(cfg: DeployConfig, *, force: bool = False) -> str:
    hash_file = q(f"{cfg.deploy_dir}/.deps.hash")
    force_flag = 1 if force else 0
    return dedent(f"""
        echo "==> deps: checking"
        want_deps=$(sha256sum pyproject.toml | awk '{{print $1}}')-cpu-py{cfg.py_tag}
        have_deps=$(cat {hash_file} 2>/dev/null || true)
        if [ {force_flag} -eq 1 ] || [ "$want_deps" != "$have_deps" ] || [ ! -x .venv/bin/uvicorn ] || ! .venv/bin/python -c "import torch; assert torch.version.cuda is None" 2>/dev/null; then
          echo "==> deps: installing (cpu)"
          uv venv --clear --python {q(cfg.python_version)} .venv
          uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu "torch>=2.5"
          uv pip install --python .venv/bin/python -e .
          printf '%s' "$want_deps" > {hash_file}
        else
          echo "deps: cached (cpu)"
        fi
    """).strip()


def _step_build_nim(cfg: DeployConfig) -> str:
    hash_file = q(f"{cfg.deploy_dir}/.nim.hash")
    so_file = q(f"{cfg.deploy_dir}/.nim.so")
    return dedent(f"""
        echo "==> nim: checking"
        want_nim=$(cat direct_evolution_together/mummy_ws.nim direct_evolution_together/config.nims direct_evolution_together/direct_evolution_together.nimble | sha256sum | awk '{{print $1}}')-py{cfg.py_tag}
        have_nim=$(cat {hash_file} 2>/dev/null || true)
        built_so=$(cat {so_file} 2>/dev/null || true)
        if [ "$want_nim" != "$have_nim" ] || [ -z "$built_so" ] || [ ! -f "$built_so" ] || [ ! -f direct_evolution_together/__pycache__/mummy_ws.hash ]; then
          echo "==> nim: rebuilding extension (compiles mummy_ws.nim)"
          [ "$want_nim" != "$have_nim" ] && rm -f direct_evolution_together/__pycache__/mummy_ws.hash 2>/dev/null || true
          .venv/bin/python -u -c {q(_NIM_BUILD_PY)} {so_file}
          printf '%s' "$want_nim" > {hash_file}
        else
          echo "nim: cached"
        fi
    """).strip()


def _step_migrate_and_stage(cfg: DeployConfig) -> str:
    mig_hash = q(f"{cfg.deploy_dir}/.mig.hash")
    db_file = q(f"{cfg.data_dir}/db.sqlite3")
    return dedent(f"""
        set -a && . {q(cfg.env_file)} && set +a
        echo "==> migrations: checking"
        want_mig=$(cat direct_evolution_together/migrations/*.py direct_evolution_together/models.py | sha256sum | awk '{{print $1}}')
        have_mig=$(cat {mig_hash} 2>/dev/null || true)
        if [ "$want_mig" != "$have_mig" ] || [ ! -f {db_file} ]; then
          echo "==> migrations: applying"
          DET_START_WS=0 .venv/bin/python manage.py migrate --noinput
          printf '%s' "$want_mig" > {mig_hash}
        else
          echo "migrations: cached"
        fi
        echo "==> islands: syncing lobby configs"
        DET_START_WS=0 .venv/bin/python manage.py split_goal_islands --from-env
        echo "==> assets: staging"
        .venv/bin/python -m direct_evolution_together.public_assets {q(cfg.assets_dir)}
    """).strip()


def _step_nginx(cfg: DeployConfig) -> str:
    nginx_b64 = q(_b64(_render_nginx_conf(cfg)))
    if cfg.nginx_vhost_file:
        vhost = q(cfg.nginx_vhost_file)
        backup = q(f"{cfg.run_dir}/{Path(cfg.nginx_vhost_file).name}.bak")
        return dedent(f"""
            echo "==> nginx: configuring"
            nginx_changed=0
            write_if_changed {q(cfg.nginx_conf)} 644 {nginx_b64} && nginx_changed=1 || true
            mkdir -p /etc/nginx/snippets
            snippet_link=/etc/nginx/snippets/{q(cfg.app_name)}.conf
            if [ "$(readlink -f "$snippet_link" 2>/dev/null || true)" != {q(cfg.nginx_conf)} ]; then
              ln -sfn {q(cfg.nginx_conf)} "$snippet_link"
              nginx_changed=1
            fi
            cp -p {vhost} {backup}
            set +e
            python3 -c {q(_NGINX_PATCH_PY)} {vhost} "$snippet_link" {q(cfg.app_name)}
            patch_rc=$?
            set -e
            if [ "$patch_rc" -eq 10 ]; then
              nginx_changed=1
            elif [ "$patch_rc" -ne 0 ]; then
              exit "$patch_rc"
            fi
            if [ "$nginx_changed" -eq 1 ]; then
              if ! nginx -t; then
                cp -p {backup} {vhost}
                exit 1
              fi
              systemctl reload nginx
            fi
        """).strip()

    avail = q(f"/etc/nginx/sites-available/{cfg.app_name}")
    enabled = q(f"/etc/nginx/sites-enabled/{cfg.app_name}")
    return dedent(f"""
        echo "==> nginx: configuring"
        nginx_changed=0
        write_if_changed {q(cfg.nginx_conf)} 644 {nginx_b64} && nginx_changed=1 || true
        mkdir -p /etc/nginx/sites-available /etc/nginx/sites-enabled
        if [ "$(readlink -f {avail} 2>/dev/null || true)" != {q(cfg.nginx_conf)} ]; then
          ln -sfn {q(cfg.nginx_conf)} {avail}
          nginx_changed=1
        fi
        if [ "$(readlink -f {enabled} 2>/dev/null || true)" != {q(cfg.nginx_conf)} ]; then
          ln -sfn {avail} {enabled}
          nginx_changed=1
        fi
        if [ "$nginx_changed" -eq 1 ]; then
          nginx -t && systemctl reload nginx
        fi
    """).strip()


def _step_supervisor_config(cfg: DeployConfig) -> str:
    ws_svc, uv_svc = q(cfg.ws_service), q(cfg.uvicorn_service)
    if cfg.process_manager == "pm2":
        return dedent(f"""
            echo "==> supervisor: configuring (pm2)"
            command -v pm2 >/dev/null 2>&1 || {{ echo "ERROR: pm2 not found on remote PATH" >&2; exit 1; }}
            if command -v systemctl >/dev/null 2>&1; then
              if systemctl is-active --quiet {ws_svc} {uv_svc} 2>/dev/null || systemctl is-enabled --quiet {ws_svc} {uv_svc} 2>/dev/null; then
                systemctl disable --now {ws_svc} {uv_svc} 2>/dev/null || true
              fi
            fi
            {_step_write_file(cfg.ecosystem_file, _render_pm2_ecosystem(cfg), "600")}
        """).strip()

    ws_unit, uv_unit = _render_systemd_units(cfg)
    return dedent(f"""
        echo "==> supervisor: configuring (systemd)"
        unit_changed=0
        write_if_changed {q(f"/etc/systemd/system/{cfg.ws_service}.service")} 644 {q(_b64(ws_unit))} && unit_changed=1 || true
        write_if_changed {q(f"/etc/systemd/system/{cfg.uvicorn_service}.service")} 644 {q(_b64(uv_unit))} && unit_changed=1 || true
        if [ "$unit_changed" -eq 1 ]; then
          systemctl daemon-reload
          systemctl enable {ws_svc} {uv_svc}
        fi
    """).strip()


def _step_supervisor_restart(cfg: DeployConfig, *, cleanup_alt: bool = False) -> str:
    ws_svc, uv_svc = q(cfg.ws_service), q(cfg.uvicorn_service)
    if cfg.process_manager == "pm2":
        drop_legacy = (
            f"pm2 delete {q(cfg.app_name)} 9>&- >/dev/null 2>&1 || true"
            if cfg.app_name not in (cfg.ws_service, cfg.uvicorn_service)
            else ""
        )
        return dedent(f"""
            echo "==> services: restarting"
            command -v pm2 >/dev/null 2>&1 || {{ echo "ERROR: pm2 not found on remote PATH" >&2; exit 1; }}
            {drop_legacy}
            if [ -f {q(cfg.ecosystem_file)} ]; then
              pm2 startOrRestart {q(cfg.ecosystem_file)} --update-env 9>&-
            else
              pm2 restart {ws_svc} {uv_svc} --update-env 9>&-
            fi
            pm2 save 9>&- >/dev/null 2>&1 || true
        """).strip()

    drop_pm2 = (
        f"command -v pm2 >/dev/null 2>&1 && pm2 delete {ws_svc} {uv_svc} 9>&- >/dev/null 2>&1 || true"
        if cleanup_alt
        else ""
    )
    return dedent(f"""
        echo "==> services: restarting"
        {drop_pm2}
        systemctl restart {ws_svc} {uv_svc}
    """).strip()


def _step_health(cfg: DeployConfig) -> str:
    checks = [
        ("ws", f"http://127.0.0.1:{cfg.ws_port}/health", 90),
        ("http", f"http://127.0.0.1:{cfg.http_port}/health/", 60),
    ]
    blocks = []
    for name, url, timeout_s in checks:
        attempts = timeout_s * 2
        blocks.append(dedent(f"""
            echo "==> health: waiting for {name} (up to {timeout_s}s)"
            for _i in $(seq 1 {attempts}); do
              if out=$(curl -fsS --connect-timeout 3 --max-time 15 {q(url)} 2>/dev/null); then
                echo "{name}: $out"
                break
              fi
              if [ "$_i" -eq {attempts} ]; then
                echo "{name}: health check failed after {timeout_s}s" >&2
                curl -fsS --connect-timeout 3 --max-time 15 {q(url)}
                exit 1
              fi
              if [ $((_i % 20)) -eq 0 ]; then
                echo "{name}: still waiting ($((_i / 2))s)"
              fi
              sleep 0.5
            done
        """).strip())
    blocks.append(dedent(f"""
        echo "==> health: verifying rendered index route"
        curl -fsS --connect-timeout 3 --max-time 15 -o /dev/null -w "index: HTTP %{{http_code}} (%{{size_download}} bytes)\\n" {q(f"http://127.0.0.1:{cfg.http_port}/")}
    """).strip())
    return "\n".join(blocks)


# ---------------------------------------------------------------------------
# Fabric tasks
# ---------------------------------------------------------------------------

@task
def setup(c):
    """Bootstrap remote OS packages, directories, nginx, and process supervisor."""
    cfg = DeployConfig.from_env()
    _run_remote(
        cfg,
        _step_dirs(cfg),
        _step_bootstrap(cfg),
        _step_supervisor_config(cfg),
        _step_nginx(cfg),
        timeout=3600,
        with_write_helper=True,
    )


@task
def deploy(c, force_deps: bool = False):
    """Sync code, install CPU deps, compile Nim if changed, migrate, update configs, and restart."""
    cfg = DeployConfig.from_env()
    print("==> syncing source", flush=True)
    _sync_source(cfg)
    _run_remote(
        cfg,
        _step_dirs(cfg),
        _step_bootstrap(cfg),
        _step_write_file(cfg.env_file, _render_env_file(cfg), "600"),
        f"cd {q(cfg.src_dir)}",
        _step_deps(cfg, force=force_deps),
        _step_build_nim(cfg),
        _step_migrate_and_stage(cfg),
        _step_supervisor_config(cfg),
        _step_nginx(cfg),
        _step_supervisor_restart(cfg),
        _step_health(cfg),
        timeout=3600,
        with_write_helper=True,
    )


@task
def reload(c):
    """Push updated .env to the server, restart services cleanly, and verify health."""
    cfg = DeployConfig.from_env()
    _run_remote(
        cfg,
        _step_dirs(cfg),
        _step_write_file(cfg.env_file, _render_env_file(cfg), "600"),
        _step_supervisor_config(cfg),
        _step_supervisor_restart(cfg, cleanup_alt=True),
        _step_health(cfg),
        timeout=600,
        with_write_helper=True,
    )


@task
def nginx(c):
    """Render, link, validate, and reload the Nginx config if changed."""
    cfg = DeployConfig.from_env()
    _run_remote(
        cfg,
        _step_dirs(cfg),
        _step_nginx(cfg),
        timeout=300,
        with_write_helper=True,
    )


@task
def restart(c):
    """Restart the WebSocket and Uvicorn servers cleanly."""
    cfg = DeployConfig.from_env()
    _run_remote(
        cfg,
        _step_supervisor_restart(cfg),
        _step_health(cfg),
        timeout=300,
    )


@task
def status(c):
    """Show PM2/systemd and local HTTP + WebSocket health status."""
    cfg = DeployConfig.from_env()
    sup = (
        f"pm2 describe {q(cfg.ws_service)} >/dev/null 2>&1 && pm2 status || pm2 list || true"
        if cfg.process_manager == "pm2"
        else f"systemctl --no-pager status {q(cfg.ws_service)} {q(cfg.uvicorn_service)} || true"
    )
    _run_remote(
        cfg,
        sup,
        f"curl -fsS --connect-timeout 3 --max-time 10 http://127.0.0.1:{cfg.ws_port}/health && echo ''",
        f"curl -fsS --connect-timeout 3 --max-time 10 http://127.0.0.1:{cfg.http_port}/health/ && echo ''",
        timeout=180,
        lock=False,
    )


@task
def logs(c, lines: int = 80):
    """Show recent logs for Uvicorn and WebSocket services."""
    cfg = DeployConfig.from_env()
    n = int(lines)
    cmd = (
        f"pm2 logs {q(cfg.ws_service + '|' + cfg.uvicorn_service)} --lines {n} --nostream"
        if cfg.process_manager == "pm2"
        else f"journalctl -u {q(cfg.ws_service)} -u {q(cfg.uvicorn_service)} -n {n} --no-pager"
    )
    _run_remote(cfg, cmd, timeout=180, lock=False)


@task
def clear(c, room: str = "lobby", goal: str = ""):
    """Clear evolution state in production for a lobby goal, the whole lobby, or a private room."""
    cfg = DeployConfig.from_env()
    payload = json.dumps({
        "password": cfg.admin_password,
        "room": (room or "lobby").strip() or "lobby",
        "goal": (goal or "").strip(),
        "action": "clear",
    })
    url = f"http://127.0.0.1:{cfg.http_port}/api/clear/"
    with cfg.connection() as conn:
        conn.run(
            f"curl -fsS --connect-timeout 5 --max-time 60 -X POST -H 'Content-Type: application/json' -d {q(payload)} {q(url)}",
            timeout=120,
            in_stream=False,
        )
