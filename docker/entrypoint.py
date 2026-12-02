"""Container entry point: prepare Ollama, then keep the watcher running.

One watcher reads every transcript and files each message under the project of the
folder the agent was in at that moment (see local_memory/projects.py).

Usage inside the container:
  llm-memory                      supervise the watcher (the default)
  llm-memory mcp <folder>         MCP server for the project that contains <folder>
  llm-memory health               exit 0 while the watcher is running
  llm-memory <memory.py args...>  any other engine command, e.g. search or recover
All settings come from environment variables; see .env.example.
"""

import http.client
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/app")
from local_memory.models import (  # noqa: E402
    EMBED_MODEL, EXTRACT_MODEL, ModelError, Ollama, ollama_address,
)
from local_memory.projects import split_paths  # noqa: E402

ENGINE = ["python", "/app/memory.py"]
HEARTBEAT = Path("/tmp/llm-memory-heartbeat")
HEARTBEAT_MAX_AGE = 30


def log(message):
    print(f"[llm-memory] {message}", flush=True)


def flag(name, default=False):
    value = os.environ.get(name, "").strip().lower()
    return default if not value else value in ("1", "true", "yes", "on")


def number(name, default, minimum):
    try:
        value = float(os.environ.get(name, default))
    except ValueError:
        sys.exit(f"{name} must be a number")
    if value < minimum:
        sys.exit(f"{name} must be at least {minimum}")
    return value


def settings():
    raw = os.environ.get("MEMORY_PROJECTS", "").strip()
    projects = [] if raw.lower() in ("", "auto") else split_paths(raw)
    # MEMORY_WORKSPACE (one folder) is the older name; both are accepted.
    workspaces = list(dict.fromkeys(split_paths(os.environ.get("MEMORY_WORKSPACES", ""))
                                    + split_paths(os.environ.get("MEMORY_WORKSPACE", ""))))
    # Every engine command started from here resolves projects from these variables.
    # An explicit project list restricts memory to those projects, so the workspaces
    # (still mounted and checked) are not passed on.
    os.environ["MEMORY_WORKSPACES"] = "" if projects else ",".join(workspaces)
    os.environ["MEMORY_PROJECTS"] = ",".join(projects)
    return {
        "projects": projects,
        "workspaces": workspaces,
        "agents": os.environ.get("MEMORY_AGENTS", "both").strip() or "both",
        "interval": number("MEMORY_INTERVAL", 3, 0.1),
        "ollama": flag("MEMORY_OLLAMA"),
        "extract_model": os.environ.get("MEMORY_EXTRACT_MODEL", "").strip() or EXTRACT_MODEL,
        "embed_model": os.environ.get("MEMORY_EMBED_MODEL", "").strip() or EMBED_MODEL,
        "pull_models": flag("MEMORY_PULL_MODELS", True),
        "ollama_wait": number("MEMORY_OLLAMA_WAIT", 180, 0),
        "claude_root": os.environ.get("MEMORY_CLAUDE_ROOT", "").strip(),
        "codex_root": os.environ.get("MEMORY_CODEX_ROOT", "").strip(),
        "include_user": flag("MEMORY_INCLUDE_USER"),
    }


def model_flags(config, watcher):
    if not config["ollama"]:
        return []
    args = ["--ollama", "--embed-model", config["embed_model"]]
    if watcher:
        args += ["--extract-model", config["extract_model"]]
    return args


def wait_for_ollama(timeout):
    deadline = time.monotonic() + timeout
    while True:
        try:
            Ollama.request("/api/version", timeout=3)
            return
        except ModelError as error:
            HEARTBEAT.touch()
            if time.monotonic() >= deadline:
                sys.exit(f"Ollama is not reachable: {error}")
            time.sleep(2)


def pull_model(name):
    """Stream an Ollama pull, logging progress and keeping the health check green."""
    host, port = ollama_address()
    connection = http.client.HTTPConnection(host, port, timeout=300)
    try:
        connection.request("POST", "/api/pull", json.dumps({"model": name, "stream": True}),
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            sys.exit(f"pull failed for {name}: Ollama returned HTTP {response.status}")
        last_logged, status = 0.0, ""
        for raw in response:
            HEARTBEAT.touch()  # a download in progress counts as healthy
            try:
                event = json.loads(raw)
            except ValueError:
                continue
            if "error" in event:
                sys.exit(f"pull failed for {name}: {event['error']}")
            status = event.get("status", status)
            total, done = event.get("total"), event.get("completed")
            if total and done is not None and time.monotonic() - last_logged >= 10:
                log(f"pulling {name}: {done / total:.0%} of {total / 1e6:.0f} MB")
                last_logged = time.monotonic()
        if status != "success":
            sys.exit(f"pull for {name} ended without success (last status: {status!r})")
    except (OSError, http.client.HTTPException) as error:
        sys.exit(f"pull failed for {name}: {error.__class__.__name__}")
    finally:
        connection.close()


def ensure_model(name, pull):
    model = Ollama(name)  # rejects cloud model tags
    try:
        model.identity()
        log(f"model ready: {model.model}")
        return
    except ModelError:
        if not pull:
            sys.exit(f"model {model.model} is missing and MEMORY_PULL_MODELS is off")
    log(f"pulling model {model.model} (first run only)")
    pull_model(model.model)
    model.identity()
    log(f"model ready: {model.model}")


def watcher_command(config):
    command = ENGINE + ["watch", "--agent", config["agents"], "--interval", str(config["interval"])]
    if config["claude_root"]:
        command += ["--claude-root", config["claude_root"]]
    if config["codex_root"]:
        command += ["--codex-root", config["codex_root"]]
    return command + model_flags(config, watcher=True)


def supervise(config):
    folders = config["projects"] or config["workspaces"]
    if not folders:
        sys.exit("set WORKSPACE_DIRS (or MEMORY_PROJECTS) to the folders to remember")
    for folder in folders:
        if not os.path.isabs(folder) or not Path(folder).is_dir():
            sys.exit(f"{folder!r} is not an absolute directory inside the container; "
                     "mount it at the same path it has on the host")
    if config["ollama"]:
        log("waiting for Ollama")
        wait_for_ollama(config["ollama_wait"])
        for name in dict.fromkeys((config["extract_model"], config["embed_model"])):
            ensure_model(name, config["pull_models"])

    child = None
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True
        if child is not None and child.poll() is None:
            child.terminate()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    mode = "rules + Ollama" if config["ollama"] else "rules only"
    for workspace in [] if config["projects"] else config["workspaces"]:
        log(f"workspace {workspace}: each git repository or top-level folder is a project")
    for project in config["projects"]:
        log(f"project {project}")
    log(f"agents={config['agents']}, mode={mode}")
    failures, started_at, restart_at = 0, 0.0, 0.0
    while not stopping:
        now = time.monotonic()
        if child is not None and child.poll() is not None:
            # A watcher that ran for a while before failing starts its backoff again.
            failures = 1 if now - started_at > 120 else failures + 1
            delay = min(60, 2 ** failures)
            log(f"watcher exited with {child.returncode}; restarting in {delay}s")
            restart_at, child = now + delay, None
        if child is None and now >= restart_at and not stopping:
            child = subprocess.Popen(watcher_command(config))
            started_at = now
            log("watcher started")
        if child is not None and child.poll() is None:
            HEARTBEAT.touch()
        time.sleep(1)
    if child is not None:
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            child.kill()
    log("stopped")


def healthy():
    try:
        return time.time() - HEARTBEAT.stat().st_mtime < HEARTBEAT_MAX_AGE
    except OSError:
        return False


def main():
    args = sys.argv[1:]
    if args == ["health"]:
        return 0 if healthy() else 1
    config = settings()
    if not args or args == ["supervise"]:
        supervise(config)
        return 0
    if args[0] == "mcp" and len(args) == 2 and not args[1].startswith("-"):
        if not Path(args[1]).is_dir():
            sys.exit(f"{args[1]!r} is not visible in the container; "
                     "it must be inside one of WORKSPACE_DIRS")
        command = ENGINE + ["mcp", "--project", args[1]] + model_flags(config, watcher=False)
        if config["include_user"]:
            command.append("--include-user")
        os.execvp(command[0], command)
    os.execvp(ENGINE[0], ENGINE + args)


if __name__ == "__main__":
    sys.exit(main())
