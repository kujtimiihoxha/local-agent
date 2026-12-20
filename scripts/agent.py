"""Manage the local Splash server and connect fx to it."""

import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = "glimmer_1_5"
SPLASH_MODEL_ID = "meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K"
HOMEBREW_INSTALL_URL = "https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh"
FX_INSTALL_URL = "https://fx.sh/setup.sh"
FX_RESPONSE_TOKENS = 32768
FX_STANDARD_EFFORTS = ("minimal", "low", "medium", "high", "xhigh", "max")
FX_DEFAULT_EFFORT = "medium"
FX_TIMEOUTS = {
    "connect_ms": 10000,
    "first_response_ms": 600000,
    "stall_ms": 600000,
}

port = os.environ.get("SPLASH_PORT", "8000")
if not (port.isascii() and port.isdigit() and len(port) <= 5 and 1 <= int(port) <= 65535):
    raise SystemExit("SPLASH_PORT must be a number from 1 to 65535.")
PORT = int(port)
URL = f"http://127.0.0.1:{PORT}"
RUNTIME = Path.home() / "Library/Application Support/Splash/runtime"
LOG = Path.home() / f".cache/local-agent/splash-{PORT}.log"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def confirm(prompt, *, default=True):
    """Ask the user for step-by-step confirmation before installing or changing anything."""
    if not sys.stdin.isatty():
        raise SystemExit(
            f"{prompt}\nCannot prompt in a non-interactive terminal. "
            "Run interactively to confirm setup."
        )
    suffix = "[Y/n]" if default else "[y/N]"
    while True:
        print(f"{prompt} {suffix} ", end="", file=sys.stderr, flush=True)
        try:
            line = sys.stdin.readline()
        except KeyboardInterrupt:
            print(file=sys.stderr)
            raise SystemExit("Setup cancelled.") from None
        if not line:
            print(file=sys.stderr)
            raise SystemExit("Setup cancelled.")
        answer = line.strip().lower()
        if not answer:
            return default
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("Please answer y or n.", file=sys.stderr)


def _prepend_path(directory):
    entries = os.environ.get("PATH", "").split(os.pathsep)
    if directory not in entries:
        os.environ["PATH"] = directory + (os.pathsep + os.environ["PATH"] if os.environ.get("PATH") else "")


def find_brew():
    brew = shutil.which("brew")
    if brew:
        return brew
    for candidate in ("/opt/homebrew/bin", "/usr/local/bin"):
        path = Path(candidate) / "brew"
        if path.is_file() and os.access(path, os.X_OK):
            _prepend_path(candidate)
            return str(path)
    return None


def ensure_brew():
    brew = find_brew()
    if brew:
        return brew
    print("Homebrew is required to install Splash.", file=sys.stderr)
    if not confirm("Install Homebrew now from https://brew.sh?"):
        raise SystemExit("Install Homebrew from https://brew.sh, then run ./agent again.")
    install_cmd = f'/bin/bash -c "$(curl -fsSL {HOMEBREW_INSTALL_URL})"'
    if subprocess.run(["/bin/bash", "-c", install_cmd]).returncode:
        raise SystemExit("Homebrew installation failed.")
    brew = find_brew()
    if not brew:
        raise SystemExit("Homebrew was installed, but `brew` is still not found on PATH.")
    return brew


def ensure_brew_tool(binary, formula, label):
    if shutil.which(binary):
        return
    brew = ensure_brew()
    if shutil.which(binary):
        return
    if not confirm(f"{label} ({binary}) is not installed. Install {formula} with Homebrew?"):
        raise SystemExit(f"{label} is required. Install it with: brew install {formula}")
    if subprocess.run([brew, "install", formula]).returncode:
        raise SystemExit(f"Failed to install {formula} with Homebrew.")
    find_brew()
    if not shutil.which(binary):
        raise SystemExit(f"Installed {formula}, but `{binary}` is still not on PATH.")


def find_fx():
    fx = shutil.which("fx")
    if fx:
        return fx
    candidates = []
    install_dir = os.environ.get("FX_INSTALL_DIR", "").strip()
    if install_dir:
        candidates.append(Path(install_dir).expanduser())
    candidates.append(Path.home() / ".local/bin")
    for directory in candidates:
        path = directory / "fx"
        if path.is_file() and os.access(path, os.X_OK):
            _prepend_path(str(directory))
            return str(path)
    return None


def ensure_fx():
    fx = find_fx()
    if fx:
        return fx
    if not confirm(f"fx is not installed. Install fx from {FX_INSTALL_URL}?"):
        raise SystemExit(f"fx is required. Install it with: curl -fsSL {FX_INSTALL_URL} | bash")
    install_cmd = f"curl -fsSL {FX_INSTALL_URL} | bash"
    if subprocess.run(["/bin/bash", "-c", install_cmd]).returncode:
        raise SystemExit("fx installation failed.")
    fx = find_fx()
    if not fx:
        raise SystemExit("fx was installed, but `fx` is still not found on PATH or in ~/.local/bin.")
    return fx


def local_weights_ready():
    base = Path.home() / "Library/Application Support/local-agent/glimmer_1_5"
    return all(
        (base / rel).is_file()
        for rel in (
            "model/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
            "model/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf",
            "assistant/config.json",
            "assistant/model.safetensors",
        )
    )


def splash_models_dir():
    override = os.environ.get("SPLASH_DATA_DIR")
    if override:
        return Path(override).expanduser() / "models"
    return Path.home() / "Library/Application Support/Splash/models"


def model_installed():
    if local_weights_ready():
        return True
    return (splash_models_dir() / SPLASH_MODEL_ID / "model.json").is_file()


def confirm_model_download():
    if ready() or running() or model_installed():
        return
    print(
        "Muse Glimmer 1.5 30B and its DFlash assistant are not downloaded yet "
        "(~21 GiB plus room for the prefix cache).",
        file=sys.stderr,
    )
    if not confirm("Download the model (~21 GiB) and start Splash now?"):
        raise SystemExit("Model download cancelled.")


def get(path):
    with HTTP.open(URL + path, timeout=3) as response:
        return json.load(response)


def running():
    """Match Splash's port record to the actual process before signalling it."""
    try:
        info = json.loads((RUNTIME / f"serve-{PORT}.lock").read_text())
        pid = int(info["pid"])
        if pid <= 1 or info["port"] != PORT or info["host"] != "127.0.0.1":
            return None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    command = subprocess.run(
        ["ps", "-ww", "-p", str(pid), "-o", "command="], text=True, capture_output=True
    ).stdout
    record = RUNTIME / f"serve-{PORT}.json"
    if ("-m server.server " in command and f"--serve-record {record} " in command
            and f"--served-model-name={MODEL}" in command.split()):
        return pid
    if ("/install/launcher.py serve " in command
            and f"--served-model-name {MODEL} " in command):
        return pid
    return None


def ready():
    try:
        with HTTP.open(URL + "/ready", timeout=2):
            pass
    except urllib.error.HTTPError as exc:
        if exc.code == 503:
            return False
        raise SystemExit(f"Unexpected server on {URL} (HTTP {exc.code}).") from exc
    except OSError:
        return False
    models = get("/v1/models")["data"]
    if not models or models[0].get("id") != MODEL or models[0].get("owned_by") != "splash":
        raise SystemExit(f"Expected Splash serving {MODEL} at {URL}.")
    return models[0]


def ensure_server():
    LOG.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Serialize simultaneous launches, including the first download.
    with LOG.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        model = ready()
        if model:
            return model
        proc = None
        if not running():
            env = {**os.environ, "_LOCAL_AGENT_CONFIRMED": "1"}
            with LOG.open("ab") as log:
                proc = subprocess.Popen(
                    [ROOT / "agent", "serve", "--port", str(PORT)],
                    stdin=subprocess.DEVNULL, stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=True,
                    env=env,
                )
        print(f"Waiting for Splash at {URL}. See {LOG}", file=sys.stderr)
        while (proc is not None and proc.poll() is None) or running():
            time.sleep(0.5)
            model = ready()
            if model:
                return model
        raise SystemExit(f"Splash stopped during startup. See {LOG}")


def write_config(path, text):
    # Preserve symlinked dotfiles and never leave a partially written config.
    path = path.resolve()
    if path.is_file() and path.read_text() == text:
        return
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        tmp.write(text)
    os.replace(tmp.name, path)


def read_config(path):
    if not path.exists():
        return {}
    text = path.read_text()
    if not text.strip():
        return {}
    data = json.loads(text)
    if not isinstance(data, dict):
        raise SystemExit(f"Expected a JSON object in {path}")
    return data


def fx_provider():
    return "splash" if PORT == 8000 else f"splash-{PORT}"


def fx_home():
    override = os.environ.get("FX_HOME", "").strip()
    if override:
        path = Path(override).expanduser()
        if not path.is_absolute():
            raise SystemExit(f"FX_HOME must be an absolute path: {override!r}")
        return path
    return Path.home() / ".fx"


def _fx_provider_config(model):
    reasoning = model.get("reasoning") or {}
    efforts = [e for e in reasoning.get("efforts", []) if e in FX_STANDARD_EFFORTS]
    vision = bool(model.get("vision") or "image" in (model.get("input_modalities") or ()))
    context_window = int(model.get("max_model_len") or model["context_length"])
    max_output_tokens = min(FX_RESPONSE_TOKENS, max(1, context_window - 1))

    metadata = {
        "context_window": context_window,
        "max_output_tokens": max_output_tokens,
        "supports_tool_use": True,
        "supports_vision": vision,
    }
    if efforts:
        metadata["reasoning_efforts"] = {e: {"reasoning_effort": e} for e in efforts}
        if FX_DEFAULT_EFFORT in efforts:
            default_effort = FX_DEFAULT_EFFORT
        elif reasoning.get("default") in efforts:
            default_effort = reasoning["default"]
        else:
            default_effort = efforts[0]
        metadata["request"] = {"reasoning_effort": default_effort}

    auth = (
        {"type": "bearer", "env": "SPLASH_API_KEY"}
        if os.environ.get("SPLASH_API_KEY")
        else {"type": "none"}
    )
    return {
        "protocol": "openai-chat-completions",
        "base_url": URL + "/v1",
        "auth": auth,
        "timeouts": dict(FX_TIMEOUTS),
        "model_metadata": {MODEL: metadata},
    }


def _render_fx_settings(target, config, provider, provider_config):
    providers = config.get("providers")
    if providers is None:
        providers = {}
    elif not isinstance(providers, dict):
        raise SystemExit(f"Expected providers to be a JSON object in {target}")

    models = config.get("models")
    if models is None:
        models = {}
    elif not isinstance(models, dict):
        raise SystemExit(f"Expected models to be a JSON object in {target}")

    updated = {
        **config,
        "providers": {**providers, provider: provider_config},
        "models": {**models, provider: MODEL},
    }
    return json.dumps(updated, indent=2) + "\n"


def configure_fx(model, *, prompt=True):
    folder = fx_home()
    target = folder / "settings.json"
    provider = fx_provider()
    provider_config = _fx_provider_config(model)

    config = read_config(target)
    desired = _render_fx_settings(target, config, provider, provider_config)
    resolved = target.resolve()
    if resolved.is_file() and resolved.read_text() == desired:
        return provider

    if prompt:
        if target.exists():
            question = f"Update the `{provider}` connection in {target} (other settings will be preserved)?"
        else:
            question = f"Create {target} with the `{provider}` connection ({URL}/v1)?"
        if not confirm(question):
            raise SystemExit(f"Cannot launch fx without configuring {target}.")

    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor = os.open(folder, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        config = read_config(target)
        desired = _render_fx_settings(target, config, provider, provider_config)
        write_config(target, desired)
    finally:
        os.close(descriptor)
    return provider


def offer_symlink():
    if not sys.stdin.isatty():
        return
    local_bin = Path.home() / ".local/bin"
    link = local_bin / "local-agent"
    if link.is_symlink():
        if link.readlink() == ROOT / "start":
            link.unlink()
            link.symlink_to(ROOT / "agent")
        return
    if link.exists():
        return
    marker = Path.home() / ".cache/local-agent/skip-symlink"
    if marker.exists():
        return
    if confirm(f"Link {link} so you can run `local-agent` from any project?"):
        local_bin.mkdir(parents=True, exist_ok=True)
        link.symlink_to(ROOT / "agent")
        path_dirs = {
            Path(entry).expanduser().resolve()
            for entry in os.environ.get("PATH", "").split(os.pathsep)
            if entry
        }
        if local_bin.resolve() not in path_dirs:
            print(
                f"Linked {link}. Add {local_bin} to your PATH to run `local-agent` anywhere.",
                file=sys.stderr,
            )
    else:
        marker.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        marker.write_text("declined\n")


def stop_server():
    pid = running()
    if not pid:
        print(f"No managed Glimmer server on port {PORT}.")
        return
    os.kill(pid, signal.SIGTERM)
    for _ in range(300):
        if running() != pid:
            print("Stopped Splash.")
            return
        time.sleep(0.1)
    raise SystemExit("Splash is still shutting down. Check the server log.")


def show_status():
    model = ready()
    if not model:
        raise SystemExit("Splash is starting." if running() else "Splash is not running.")
    status = get("/status")
    disk, ane = status["disk"], status["ane_ffn"]
    kv_format = ((status.get("identity") or {}).get("kv") or {}).get("format")
    verify_rows = status.get("verify_rows")
    extras = [
        part
        for part in (
            f"{kv_format} KV" if kv_format else None,
            f"verify {verify_rows}" if verify_rows else None,
        )
        if part
    ]
    suffix = f" · {' · '.join(extras)}" if extras else ""
    print(f"Splash · {MODEL} · {URL}/v1 · {model['max_model_len']:,} tokens{suffix}")
    if ane["state"] == "split":
        print(f"GPU + Neural Engine · up to {ane['share']:.0%} of the feed-forward layer on ANE")
    else:
        print(f"GPU · {ane['reason']}")
    if disk.get("off_reason"):
        print(f"SSD cache off · {disk['off_reason']}")
    else:
        kind = "Persistent" if disk["persistent"] else "Temporary"
        print(f"{kind} cache · {disk['used_bytes']/2**20:.1f} MiB used · "
              f"{disk['limit_bytes']/2**30:.1f} GiB limit · "
              f"{status['cache']['reused_disk_tokens']:,} tokens restored from disk")


def run_fx(args):
    if args[:1] == ("--",):
        args = args[1:]
    if args in [("--help",), ("-h",), ("help",), ("--version",), ("-v",)]:
        fx = find_fx()
        if fx:
            os.execvp(fx, ["fx", *args])

    ensure_brew_tool("splash", "incoai/tap/splash", "Splash")
    fx = ensure_fx()
    if args in [("--help",), ("-h",), ("help",), ("--version",), ("-v",)]:
        os.execvp(fx, ["fx", *args])

    confirm_model_download()
    model = ensure_server()
    provider = configure_fx(model)
    offer_symlink()
    os.environ.setdefault("FX_PROVIDER", provider)
    os.environ.setdefault("FX_MODEL", MODEL)
    # When permission_mode is unset, default to `ask` instead of fx's `auto`
    # so the permission reviewer does not make extra 30B requests on Splash.
    # Saved permission_mode in settings.json, FX_PERMISSION_MODE, and CLI flags
    # (--auto, --full-access, --ask) all remain respected.
    if "FX_PERMISSION_MODE" not in os.environ:
        saved = read_config(fx_home() / "settings.json")
        if not saved.get("permission_mode"):
            os.environ["FX_PERMISSION_MODE"] = "ask"
    os.execvp(fx, ["fx", *args])


def main(action, *args):
    if action == "stop":
        return stop_server()
    if action == "status":
        return show_status()
    if action == "setup-splash":
        return ensure_brew_tool("splash", "incoai/tap/splash", "Splash")
    if action == "confirm-model":
        return confirm_model_download()
    if action == "run":
        return run_fx(args)
    raise SystemExit(f"Unknown command: {action}")


if __name__ == "__main__":
    try:
        main(*sys.argv[1:])
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
