"""Container entry point: prepare Ollama, then keep one watcher running per project.

Usage inside the container:
  llm-memory                      supervise watchers (the default)
  llm-memory mcp <project>        MCP server using the container's settings
  llm-memory health               exit 0 while every watcher is running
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
from local_memory.capture import parse, read_record  # noqa: E402
from local_memory.models import (  # noqa: E402
    EMBED_MODEL, EXTRACT_MODEL, ModelError, Ollama, ollama_address,
)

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
    auto = raw.lower() in ("", "auto")
    projects = [] if auto else [p.strip() for p in raw.split(",") if p.strip()]
    return {
        "auto": auto,
        "projects": projects,
        "workspace": os.environ.get("MEMORY_WORKSPACE", "").strip(),
        "discover_interval": number("MEMORY_DISCOVER_INTERVAL", 30, 1),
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


def transcript_cwd(path, agent):
    """Return the working directory a transcript was recorded in, or '' if not yet known."""
    cwd, session = "", ""
    try:
        with path.open("rb") as stream:
            for _ in range(50):
                record = read_record(stream)
                if record is None:
                    break
                cwd, session, _, _ = parse(record, agent, cwd, session)
                if isinstance(cwd, str) and os.path.isabs(cwd):
                    return cwd
    except OSError:
        pass
    return ""


def discover(config, cache):
    """Projects under the workspace that either agent has recorded a session in."""
    workspace = Path(config["workspace"]).resolve()
    roots = [("claude", config["claude_root"], "*/*.jsonl"),
             ("codex", config["codex_root"], "**/rollout-*.jsonl")]
    found = set()
    for agent, root, pattern in roots:
        if config["agents"] not in ("both", agent) or not root or not Path(root).is_dir():
            continue
        for path in Path(root).glob(pattern):
            if path not in cache:
                cwd = transcript_cwd(path, agent)
                if not cwd:
                    continue  # look again on the next scan
                cache[path] = str(Path(cwd).resolve())
            project = Path(cache[path])
            if project.is_dir() and (project == workspace or workspace in project.parents):
                found.add(str(project))
    return found


def watcher_command(config, project):
    command = ENGINE + ["watch", "--project", project, "--agent", config["agents"],
                        "--interval", str(config["interval"])]
    if config["claude_root"]:
        command += ["--claude-root", config["claude_root"]]
    if config["codex_root"]:
        command += ["--codex-root", config["codex_root"]]
    return command + model_flags(config, watcher=True)


def supervise(config):
    if config["auto"]:
        if not config["workspace"] or not Path(config["workspace"]).is_dir():
            sys.exit("MEMORY_PROJECTS=auto needs WORKSPACE_DIR mounted at the same path")
    for project in config["projects"]:
        if not os.path.isabs(project) or not Path(project).is_dir():
            sys.exit(f"project {project!r} is not an absolute directory inside the container; "
                     "mount it at the same path it has on the host")
    if config["ollama"]:
        log("waiting for Ollama")
        wait_for_ollama(config["ollama_wait"])
        for name in dict.fromkeys((config["extract_model"], config["embed_model"])):
            ensure_model(name, config["pull_models"])

    children = {}
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True
        for child in children.values():
            if child is not None and child.poll() is None:
                child.terminate()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    projects = list(config["projects"])
    failures, started_at, restart_at = {}, {}, {}
    cache, next_scan = {}, 0.0
    mode = "rules + Ollama" if config["ollama"] else "rules only"
    scope = f"every project under {config['workspace']}" if config["auto"] \
        else f"{len(projects)} project(s)"
    log(f"watching {scope}, agents={config['agents']}, mode={mode}")
    while not stopping:
        now = time.monotonic()
        if config["auto"] and now >= next_scan:
            for project in sorted(discover(config, cache) - set(projects)):
                projects.append(project)
                log(f"found project {project}")
            next_scan = now + config["discover_interval"]
        for project in projects:
            failures.setdefault(project, 0)
            started_at.setdefault(project, 0.0)
            restart_at.setdefault(project, 0.0)
            child = children.get(project)
            if child is not None and child.poll() is None:
                continue  # still running
            if child is not None:
                # A watcher that ran for a while before failing starts its backoff again.
                failures[project] = 1 if now - started_at[project] > 120 else failures[project] + 1
                delay = min(60, 2 ** failures[project])
                log(f"watcher for {project} exited with {child.returncode}; restarting in {delay}s")
                restart_at[project] = now + delay
                children[project] = None
            elif now >= restart_at[project] and not stopping:
                children[project] = subprocess.Popen(watcher_command(config, project))
                started_at[project] = now
                log(f"watcher started for {project}")
        if all(child is not None and child.poll() is None for child in children.values()):
            HEARTBEAT.touch()
        time.sleep(1)
    for child in children.values():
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
            sys.exit(f"project {args[1]!r} is not visible in the container; "
                     "it must be inside WORKSPACE_DIR")
        command = ENGINE + ["mcp", "--project", args[1]] + model_flags(config, watcher=False)
        if config["include_user"]:
            command.append("--include-user")
        os.execvp(command[0], command)
    os.execvp(ENGINE[0], ENGINE + args)


if __name__ == "__main__":
    sys.exit(main())
