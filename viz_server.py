#!/usr/bin/env python3
"""Localhost-only server for the Plato's Distillery live dashboard.

Static files under /library/results/, including /library/results/runs/, are
sent with no-store headers. POST /api/runs starts one run from the page.
POST /api/benchmarks starts benchmark.py. POST /api/fact-tests starts one
single-fact trial or bake. Only one of those jobs runs at a time.
POST /api/runs/stop ends a running run or fact test and marks it stopped.
A bake that exits on its own is started again in the same run folder: from
the last kept cell once there is a bake checkpoint, and before that from the
top with the cube cells already scored read back instead of generated again.
It gives up after MAX_RESTARTS restarts of one run, or after
MAX_STALLED_RESTARTS restarts in a row that saved no new progress.
The benchmark rewrites library/results/benchmarks/progress.json while it runs,
and GET /api/benchmark-status returns that file with the running record.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import fact_index

ROOT = Path(__file__).resolve().parent
LIBRARY = ROOT / "library"
FACTS_DIR = LIBRARY / "facts"
PROMPTS_DIR = LIBRARY / "prompts"
RESULTS_DIR = LIBRARY / "results"
BENCHMARKS_DIR = RESULTS_DIR / "benchmarks"
FACT_TESTS_DIR = RESULTS_DIR / "fact-tests"
FACT_INDEX_DIR = RESULTS_DIR / "fact-index"
FACT_TEST_ID_RE = re.compile(r"^[0-9]{8}-[0-9]{6}(?:-[0-9]+)?$")
WEIGHTS_DIR = LIBRARY / "weights"
BLOCKED_PREFIXES = ("/.venv/", "/hf-cache/", "/.git/", "/library/weights/")
DEFAULT_DONOR = "library/weights/Qwen2.5-1.5B"
DEFAULT_RECIPIENT = "library/weights/SmolLM2-1.7B"
DEFAULT_FACTS = "facts_training_500.json"
DEFAULT_PROMPTS = "prompts_all.json"
DEFAULT_PASSES = 1
MAX_PASSES = 10
DEFAULT_ECHO_LAYERS = (7, 17, 19, 21)
DEFAULT_RECIPIENT_LAYERS = tuple(range(7))
# What a run saved before the layer and echo options existed used.
LEGACY_LAYERS = (5, 7, 9)
LEGACY_ECHO_POOL = "last"
ECHO_POOLS = ("last", "mean", "first-last")
DEFAULT_ECHO_POOL = "mean"
ECHO_SCALES = (1.0, 1.5, 2.0, 3.0)
# The bake's cell order: bottom up (R0 -> R6) or top down (R6 -> R0).
LAYER_ORDERS = ("up", "down")
BATCH_SIZE_CHOICES = (72, 128, 192, 256)
DEFAULT_BATCH_SIZE = 256
DEFAULT_BENCH_BASE = "library/weights/SmolLM2-1.7B"
DEFAULT_BENCH_EDITED = "library/weights/edited"
DEFAULT_BENCH_FACTS = "facts_training_500.json"
BENCH_SUITES = ("transfer", "core", "card")
# One live poll should not pull a whole events log into the browser.
RANGE_BYTES = 256 * 1024
_RANGE_RE = re.compile(r"bytes=(\d+)-(\d*)$")
_ABS_PATH_RE = re.compile(r"^[A-Za-z]:")

_run_lock = threading.Lock()
_run_proc: subprocess.Popen | None = None
_run_kind: str | None = None
_console_proc: subprocess.Popen | None = None
_user_stop = False
_queued_fast_exits: int | None = None
_queued_restart_state: dict | None = None
_cuda_lock = threading.Lock()
_cuda_ready: bool | None = None
WATCH_NAME = "run_watch.json"
# A crash during model load dies in a few seconds and would loop. A crash
# while scoring a cell takes longer than this and is worth starting again.
FAST_EXIT_SECONDS = 20
MAX_FAST_EXITS = 3
RESTART_PAUSE_SECONDS = 5
# A crash late in a run is restarted, but not forever: stop after this many
# restarts of one run, or after this many restarts in a row that saved no new
# cube cell and moved the bake cursor nowhere.
MAX_RESTARTS = 25
MAX_STALLED_RESTARTS = 3


def python_executable() -> Path:
    candidates = (
        ROOT / ".venv" / "Scripts" / "python.exe",
        ROOT / ".venv" / "bin" / "python",
        ROOT.parent / ".venv" / "Scripts" / "python.exe",
        ROOT.parent / ".venv" / "bin" / "python",
        Path(sys.executable),
    )
    for path in candidates:
        if path.is_file():
            return path
    return Path(sys.executable)


def list_facts() -> list[dict]:
    rows = []
    for path in sorted(FACTS_DIR.glob("facts_*.json")):
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, list):
            continue
        relations: list[str] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            relation = item.get("relation")
            if isinstance(relation, str) and relation not in relations:
                relations.append(relation)
        rows.append(
            {
                "id": path.name,
                "title": path.name,
                "n": len(data),
                "relations": relations,
            }
        )
    rows.sort(key=lambda row: (row["id"] != DEFAULT_FACTS, row["id"]))
    return rows


def prompt_templates(data) -> list[str] | None:
    if not isinstance(data, list) or not data:
        return None
    templates: list[str] = []
    for item in data:
        if isinstance(item, str):
            template = item
        elif isinstance(item, dict) and isinstance(item.get("template"), str):
            template = item["template"]
        else:
            return None
        if "{answer}" not in template and "{subject}" not in template:
            return None
        try:
            template.format(answer="answer", question="question", subject="subject")
        except (KeyError, IndexError, ValueError):
            return None
        templates.append(template)
    return templates


def list_prompts() -> list[dict]:
    rows = []
    if not PROMPTS_DIR.is_dir():
        return rows
    for path in sorted(PROMPTS_DIR.glob("prompts_*.json")):
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        templates = prompt_templates(data)
        if not templates:
            continue
        rows.append(
            {
                "id": path.name,
                "title": path.name,
                "n": len(templates),
                "templates": templates,
            }
        )
    rows.sort(key=lambda row: (row["id"] != DEFAULT_PROMPTS, row["id"]))
    return rows


def model_n_layers(model_id: str) -> int | None:
    """num_hidden_layers from the model's config.json, or None when not found."""
    candidates = [ROOT / model_id]
    parts = [part for part in str(model_id).split("/") if part]
    if len(parts) >= 2:
        name = "models--" + "--".join(parts)
        for cache in (ROOT / "hf-cache", ROOT.parent / "hf-cache"):
            for sub in (cache / name, cache / "hub" / name):
                candidates.extend(sorted((sub / "snapshots").glob("*")))
    for folder in candidates:
        config = folder / "config.json"
        try:
            if not config.is_file():
                continue
            data = json.loads(config.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        n = data.get("num_hidden_layers") if isinstance(data, dict) else None
        if type(n) is int and n > 0:
            return n
    return None


def list_weights() -> list[dict]:
    weights: list[dict] = []
    seen: set[str] = set()

    def add(model_id: str, label: str) -> None:
        if not model_id or model_id in seen:
            return
        seen.add(model_id)
        weights.append({"id": model_id, "label": label, "n_layers": model_n_layers(model_id)})

    add(DEFAULT_DONOR, Path(DEFAULT_DONOR).name)
    add(DEFAULT_RECIPIENT, Path(DEFAULT_RECIPIENT).name)
    cached: list[str] = []
    for cache in (ROOT / "hf-cache", ROOT.parent / "hf-cache"):
        if not cache.is_dir():
            continue
        for folder in cache.glob("models--*"):
            if not folder.is_dir():
                continue
            parts = [part for part in folder.name[len("models--") :].split("--") if part]
            if len(parts) < 2:
                continue
            cached.append("/".join(parts))
    for model_id in sorted(set(cached)):
        add(model_id, model_id)
    if WEIGHTS_DIR.is_dir():
        for folder in sorted(WEIGHTS_DIR.iterdir()):
            if not folder.is_dir() or not (folder / "config.json").is_file():
                continue
            if folder.name.endswith((".partial", ".old")):
                continue
            add(folder.relative_to(ROOT).as_posix(), folder.name)
    return weights


def run_options() -> dict:
    with _run_lock:
        busy = _run_proc is not None and _run_proc.poll() is None
    if not busy:
        busy = bool(_run_pids() or _fact_test_pids())
    return {
        "facts": list_facts(),
        "prompts": list_prompts(),
        "weights": list_weights(),
        "defaults": {
            "facts": DEFAULT_FACTS,
            "prompts": DEFAULT_PROMPTS,
            "donor": "none",
            "recipient": DEFAULT_RECIPIENT,
            "passes": DEFAULT_PASSES,
            "echo_layers": list(DEFAULT_ECHO_LAYERS),
            "recipient_layers": list(DEFAULT_RECIPIENT_LAYERS),
            "echo_pool": DEFAULT_ECHO_POOL,
            "echo_scale": 1,
            "auto_restart": False,
            "weight_update": "preserved",
            "layer_order": "up",
            "batch_size": DEFAULT_BATCH_SIZE,
            "delta_facts": "",
        },
        "max_passes": MAX_PASSES,
        "busy": busy,
    }


def _script_pids(script: str) -> list[int]:
    """PIDs of running Python processes whose command line names `script`."""
    if sys.platform == "win32":
        query = (
            "Get-CimInstance Win32_Process -Filter \"Name = 'python.exe'\" | "
            f"Where-Object {{ $_.CommandLine -and $_.CommandLine -like '*{script}*' }} | "
            "ForEach-Object { $_.ProcessId }"
        )
        cmd = ["powershell", "-NoProfile", "-Command", query]
    else:
        cmd = ["ps", "-eo", "pid=,args="]
    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    pids = []
    me = os.getpid()
    for line in completed.stdout.splitlines():
        line = line.strip()
        if sys.platform == "win32":
            if line.isdigit():
                pids.append(int(line))
            continue
        pid, _, cmdline = line.partition(" ")
        if not pid.isdigit() or int(pid) == me:
            continue
        if script in cmdline and "python" in cmdline.split(" ", 1)[0].lower():
            pids.append(int(pid))
    return pids


def _run_pids() -> list[int]:
    return _script_pids("distill.py")


def _fact_test_pids() -> list[int]:
    return _script_pids("fact_test.py")


def _benchmark_pids() -> list[int]:
    return _script_pids("benchmark.py")


def _probe_cuda() -> bool:
    py = python_executable()
    try:
        completed = subprocess.run(
            [str(py), "-c", "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"],
            cwd=str(ROOT),
            capture_output=True,
            timeout=180,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return completed.returncode == 0


def cuda_available() -> bool:
    global _cuda_ready
    with _cuda_lock:
        if _cuda_ready is None:
            _cuda_ready = _probe_cuda()
        return _cuda_ready


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _read_json_object(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def run_log_command() -> str:
    """PowerShell line that follows the run's console output."""
    return f"Get-Content -LiteralPath '{RESULTS_DIR / 'viz_run.log'}' -Wait -Tail 50"


def _run_console_pids() -> list[int]:
    """Output windows that run_console.ps1 has open, including ones from an
    earlier viz server."""
    if sys.platform != "win32":
        return []
    script = (
        "Get-CimInstance Win32_Process -Filter \"Name = 'powershell.exe'\" | "
        "Where-Object { $_.ProcessId -ne $PID -and $_.CommandLine -and "
        "$_.CommandLine -like '*run_console.ps1*' } | "
        "ForEach-Object { $_.ProcessId }"
    )
    try:
        completed = subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [int(line.strip()) for line in completed.stdout.splitlines() if line.strip().isdigit()]


def open_run_console() -> bool:
    """Open a window on this PC that shows the run's output as it is written.

    Windows only. The window only reads viz_run.log and viz_run.err, so the run,
    Stop and auto-restart do not depend on it. An open window follows the next
    run too, so a second one is not opened. PLATO_RUN_CONSOLE=0 turns this off.
    Returns True when a window is open.
    """
    global _console_proc
    if sys.platform != "win32" or os.environ.get("PLATO_RUN_CONSOLE", "1") == "0":
        return False
    if _console_proc is not None and _console_proc.poll() is None:
        return True
    if _run_console_pids():
        return True
    command = [
        "powershell",
        "-NoProfile",
        "-NoExit",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(ROOT / "run_console.ps1"),
        "-Log",
        str(RESULTS_DIR / "viz_run.log"),
        "-Err",
        str(RESULTS_DIR / "viz_run.err"),
    ]
    try:
        _console_proc = subprocess.Popen(
            command,
            cwd=str(ROOT),
            creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
        )
    except OSError:
        _console_proc = None
        return False
    return True


def _pid_alive(pid: int) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        kernel = ctypes.windll.kernel32
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.OpenProcess.argtypes = [ctypes.c_uint, ctypes.c_int, ctypes.c_uint]
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        kernel.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _clear_progress_if_pid(pid: int) -> None:
    path = BENCHMARKS_DIR / "progress.json"
    data = _read_json_object(path)
    if data and data.get("pid") != pid:
        return
    try:
        path.unlink()
    except OSError:
        pass


def _clear_running_if_pid(pid: int) -> None:
    path = BENCHMARKS_DIR / "running.json"
    data = _read_json_object(path)
    if not data or data.get("pid") != pid:
        return
    try:
        path.unlink()
    except OSError:
        pass
    _clear_progress_if_pid(pid)


def _reconcile_running() -> None:
    path = BENCHMARKS_DIR / "running.json"
    data = _read_json_object(path)
    if not data:
        return
    pid = data.get("pid")
    if _pid_alive(pid):
        return
    try:
        path.unlink()
    except OSError:
        pass


def _checkpoint_rel(value: object) -> tuple[str | None, str | None]:
    if not isinstance(value, str) or not value.strip():
        return None, "Choose base and edited checkpoints."
    raw = value.strip().replace("\\", "/")
    if "\x00" in raw or raw.startswith("/") or _ABS_PATH_RE.match(raw):
        return None, "Checkpoint not found."
    candidate = (ROOT / raw).resolve()
    try:
        candidate.relative_to(ROOT)
    except ValueError:
        return None, "Checkpoint not found."
    if not candidate.is_dir() or not (candidate / "config.json").is_file():
        return None, "Checkpoint not found."
    return candidate.relative_to(ROOT).as_posix(), None


def benchmark_options() -> dict:
    with _run_lock:
        child_busy = _run_proc is not None and _run_proc.poll() is None
    busy = child_busy or bool(_run_pids() or _benchmark_pids() or _fact_test_pids())
    running = _read_json_object(BENCHMARKS_DIR / "running.json")
    if running and not _pid_alive(running.get("pid")):
        running = None
    return {
        "defaults": {
            "suite": "transfer",
            "base": DEFAULT_BENCH_BASE,
            "edited": DEFAULT_BENCH_EDITED,
            "facts": DEFAULT_BENCH_FACTS,
            "device": "cuda" if cuda_available() else "cpu",
            "batch_size": 4,
        },
        "facts": list_facts(),
        "busy": busy or running is not None,
        "running": running,
    }


def _live_progress() -> dict | None:
    progress = _read_json_object(BENCHMARKS_DIR / "progress.json")
    if not progress or not _pid_alive(progress.get("pid")):
        return None
    return progress


def benchmark_status() -> dict:
    running = _read_json_object(BENCHMARKS_DIR / "running.json")
    if running and not _pid_alive(running.get("pid")):
        running = None
    progress = _live_progress()
    if running and progress and progress.get("pid") != running.get("pid"):
        progress = None
    if running is None and progress:
        running = {
            "suite": progress.get("suite"),
            "base": progress.get("base"),
            "edited": progress.get("edited"),
            "device": progress.get("device"),
            "pid": progress.get("pid"),
            "started": progress.get("started"),
        }
    return {
        "running": running,
        "progress": progress,
        "launch": _read_json_object(BENCHMARKS_DIR / "launch.json"),
    }


def _watch_benchmark(proc: subprocess.Popen, stdout, stderr, running: dict) -> None:
    try:
        proc.wait()
    finally:
        err_text = ""
        try:
            stderr.flush()
            stderr.seek(0)
            err_text = stderr.read()[-4000:]
        except OSError:
            pass
        stdout.close()
        stderr.close()
        _clear_running_if_pid(running.get("pid"))
        if proc.returncode == 0:
            return
        _write_json(
            BENCHMARKS_DIR / "launch.json",
            {
                "status": "error",
                "code": proc.returncode,
                "suite": running.get("suite"),
                "stderr": err_text.strip(),
                "stdout_file": running.get("stdout_file"),
                "stderr_file": running.get("stderr_file"),
            },
        )


def start_benchmark(payload: dict) -> tuple[int, dict]:
    global _run_proc, _run_kind
    if not isinstance(payload, dict):
        return 400, {"error": "Expected a JSON object."}
    suite = payload.get("suite", "transfer")
    if suite not in BENCH_SUITES:
        return 400, {"error": "Choose a suite."}
    base, base_error = _checkpoint_rel(payload.get("base"))
    edited, edited_error = _checkpoint_rel(payload.get("edited"))
    if base is None or edited is None:
        return 400, {"error": base_error or edited_error or "Choose base and edited checkpoints."}
    device = payload.get("device")
    if device not in {"cuda", "cpu"}:
        return 400, {"error": "Choose cuda or cpu."}
    if device == "cuda" and not cuda_available():
        return 400, {"error": "CUDA was requested and is not available."}
    batch = payload.get("batch_size", 4)
    if type(batch) is not int or batch < 1:
        return 400, {"error": "Batch size must be an integer of at least 1."}
    facts = payload.get("facts") or DEFAULT_BENCH_FACTS
    held_out = payload.get("held_out") or ""
    allowed_facts = {row["id"] for row in list_facts()}
    if facts not in allowed_facts:
        return 400, {"error": "Choose a facts file from library/facts."}
    if held_out and held_out not in allowed_facts:
        return 400, {"error": "Choose held-out facts from library/facts."}
    if held_out and held_out == facts:
        return 400, {"error": "Held-out facts must be a different file."}
    if not (ROOT / "benchmark.py").is_file():
        return 500, {"error": "Could not start the benchmark."}

    py = python_executable()
    command = [
        str(py),
        "-u",
        str(ROOT / "benchmark.py"),
        "--suite",
        suite,
        "--base",
        base,
        "--edited",
        edited,
        "--device",
        device,
        "--batch-size",
        str(batch),
        "--facts",
        str(FACTS_DIR / facts),
    ]
    if held_out:
        command.extend(["--held-out", str(FACTS_DIR / held_out)])
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    BENCHMARKS_DIR.mkdir(parents=True, exist_ok=True)
    with _run_lock:
        if _run_proc is not None and _run_proc.poll() is None:
            return 409, {"error": "A run is already in progress."}
        if _run_pids() or _benchmark_pids() or _fact_test_pids():
            return 409, {"error": "A run is already in progress."}
        try:
            (BENCHMARKS_DIR / "progress.json").unlink()
        except OSError:
            pass
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        stdout_path = BENCHMARKS_DIR / f"launch-{stamp}.out"
        stderr_path = BENCHMARKS_DIR / f"launch-{stamp}.err"
        stdout = stdout_path.open("w+", encoding="utf-8")
        stderr = stderr_path.open("w+", encoding="utf-8")
        stdout.write(" ".join(command) + "\n")
        stdout.flush()
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        try:
            proc = subprocess.Popen(
                command,
                cwd=str(ROOT),
                stdout=stdout,
                stderr=stderr,
                env=env,
                creationflags=flags,
                start_new_session=sys.platform != "win32",
            )
        except OSError:
            stdout.close()
            stderr.close()
            return 500, {"error": "Could not start the benchmark."}
        _run_proc = proc
        _run_kind = "benchmark"
        running = {
            "suite": suite,
            "base": base,
            "edited": edited,
            "device": device,
            "batch_size": batch,
            "pid": proc.pid,
            "started": datetime.now().replace(microsecond=0).isoformat(timespec="seconds"),
            "stdout_file": stdout_path.relative_to(ROOT).as_posix(),
            "stderr_file": stderr_path.relative_to(ROOT).as_posix(),
        }
        _write_json(BENCHMARKS_DIR / "running.json", running)
        launch = BENCHMARKS_DIR / "launch.json"
        try:
            launch.unlink()
        except OSError:
            pass
        threading.Thread(
            target=_watch_benchmark,
            args=(proc, stdout, stderr, running),
            daemon=True,
        ).start()
    return 200, {"ok": True, "pid": proc.pid, "suite": suite}


def restart_choice(
    *,
    returncode: int | None,
    user_stop: bool,
    auto: bool,
    has_plan: bool,
    elapsed: float,
    fast_exits: int,
    has_run_dir: bool = False,
) -> str:
    """What to do after the bake process ends.

    "resume" continues the run in its own folder: from the bake checkpoint
    when there is one, otherwise from the top with the saved cube cells read
    back instead of scored again. "relaunch" starts the same command again in
    a new folder, which only happens when the crashed run's folder is not
    known. "leave" keeps it stopped.
    """
    if user_stop or not auto or returncode == 0:
        return "leave"
    if elapsed < FAST_EXIT_SECONDS and fast_exits + 1 >= MAX_FAST_EXITS:
        return "leave"
    if has_plan or has_run_dir:
        return "resume"
    return "relaunch"


def run_progress(run_dir: Path | None) -> list | None:
    """What a run has saved so far: scored cube cells and the bake cursor."""
    if run_dir is None:
        return None
    cells_dir = run_dir / "cube_cells"
    try:
        n_cells = sum(1 for _ in cells_dir.glob("*.json")) if cells_dir.is_dir() else 0
    except OSError:
        n_cells = 0
    try:
        cursor = (run_dir / "bake_cursor.json").read_text(encoding="utf-8")
    except OSError:
        cursor = ""
    return [n_cells, cursor]


def restart_limit(
    *, restarts: int, stalls: int, before: list | None, now: list | None
) -> tuple[int, int, str | None]:
    """Count one more restart. Returns (restarts, stalls, reason to give up or None)."""
    restarts += 1
    if before is not None and now is not None and now == before:
        stalls += 1
    else:
        stalls = 0
    if restarts > MAX_RESTARTS:
        return restarts, stalls, (
            f"Bake crashed {MAX_RESTARTS} times in this run. Leaving it stopped."
        )
    if stalls >= MAX_STALLED_RESTARTS:
        return restarts, stalls, (
            f"Bake crashed {stalls} times in a row without saving any new progress. "
            "Leaving it stopped."
        )
    return restarts, stalls, None


def _watch_path() -> Path:
    return RESULTS_DIR / WATCH_NAME


def _clear_watch() -> None:
    try:
        _watch_path().unlink()
    except OSError:
        pass


def _runs_dir() -> Path:
    return (RESULTS_DIR / "runs").resolve()


def _run_dir_from_resume(value) -> Path | None:
    """A resume path the server itself stored. None when it is not one run directory."""
    if not isinstance(value, str) or not value.strip():
        return None
    path = Path(value).expanduser().resolve()
    try:
        path.relative_to(_runs_dir())
    except ValueError:
        return None
    if path.parent != _runs_dir() or not path.is_dir():
        return None
    return path


RUN_SETTINGS_NAME = "run_settings.json"
RESUME_OVERRIDES = ("batch_size", "auto_restart")


def _plan_stamp(plan_path: Path) -> dict | None:
    """The settings at the end of a bake plan, without loading its facts.

    A plan is the run's stamp with "facts" replaced by the fact list, so the
    other keys follow that list at the end of the file.
    """
    try:
        size = plan_path.stat().st_size
        with plan_path.open("rb") as handle:
            handle.seek(max(0, size - 65536))
            tail = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    at = tail.rfind('"facts_sha256"')
    if at < 0:
        return None
    try:
        stamp = json.loads("{" + tail[at:])
    except json.JSONDecodeError:
        return None
    return stamp if isinstance(stamp, dict) else None


def _first_event(events_path: Path) -> dict | None:
    try:
        with events_path.open("r", encoding="utf-8") as handle:
            row = json.loads(handle.readline() or "null")
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    return row if isinstance(row, dict) and row.get("type") == "run_start" else None


def _facts_by_sha() -> dict[str, str]:
    found = {}
    for path in sorted(FACTS_DIR.glob("*.json")):
        digest = hashlib.sha256()
        try:
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(chunk)
        except OSError:
            continue
        found[digest.hexdigest()] = path.name
    return found


def _derived_settings(run_dir: Path, facts_by_sha: dict[str, str]) -> tuple[dict | None, str]:
    """Settings for a run started before run_settings.json existed.

    The bake plan's stamp has the facts, prompts, recipient and layers; the
    run_start event has the donor, passes and echo options.
    """
    stamp = _plan_stamp(run_dir / "bake_plan.json")
    if stamp is None:
        return None, "it was started before runs saved their settings, and has no bake plan to read them from"
    start = _first_event(run_dir / "events.jsonl") or {}
    facts = facts_by_sha.get(str(stamp.get("facts_sha256")))
    if facts is None:
        return None, "its questions file is no longer in library/facts"
    prompts = Path(str(stamp.get("prompts") or "")).name
    if not prompts or not (PROMPTS_DIR / prompts).is_file():
        return None, "its prompt library is no longer in library/prompts"
    if int(stamp.get("key_prefixes") or 0):
        return None, "it used a bake key with prefixes, which was removed"
    if float(stamp.get("start_weight") or 0):
        return None, "it used prompt starts, which was removed"
    donor = start.get("donor")
    settings = {
        "facts": facts,
        "prompts": prompts,
        "donor": "none" if start.get("no_donor") or not donor else str(donor),
        "recipient": str(stamp.get("recipient") or start.get("recipient") or ""),
        "passes": int(start.get("passes") or 1),
        "echo_layers": [int(x) for x in stamp.get("echo_layers") or LEGACY_LAYERS],
        "recipient_layers": [int(x) for x in stamp.get("recipient_layers") or LEGACY_LAYERS],
        "echo_pool": str(start.get("echo_pool") or LEGACY_ECHO_POOL),
        "echo_scale": float(start.get("echo_scale") or 1),
        # A plan saved before the choice existed used the exact solve.
        "weight_update": stamp.get("weight_update")
        if stamp.get("weight_update") in ("classic", "preserved")
        else "classic",
        # A plan saved before the choice existed went bottom up.
        "layer_order": "down" if stamp.get("layer_order") == "down" else "up",
    }
    return settings, ""


def _run_stage(run_dir: Path) -> str:
    """Where a stopped run would go on from, in words. Empty when nowhere."""
    plan = run_dir / "bake_plan.json"
    stamp = _plan_stamp(plan) if plan.is_file() else None
    if stamp is not None:
        n = stamp.get("n_targets")
        cursor = _read_json_object(run_dir / "bake_cursor.json")
        if cursor:
            kept = len(cursor.get("kept") or [])
            score = f"{cursor.get('full_hits')}/{cursor.get('full_n')} correct"
            done = cursor.get("done_facts")
            if isinstance(done, list):
                return f"Bake: {len(done)} of {n} facts finished, {kept} kept, {score}"
            fact = int(cursor.get("next_fact") or 0) + 1
            return f"Bake: fact {fact} of {n}, {kept} kept, {score}"
        return f"Bake: {n} facts planned, none tried yet"
    cells = run_dir / "cube_cells"
    n_cells = len(list(cells.glob("*.json"))) if cells.is_dir() else 0
    return f"Cube: {n_cells} cells saved" if n_cells else ""


def _job_busy() -> bool:
    return bool(
        (_run_proc is not None and _run_proc.poll() is None)
        or _run_pids()
        or _benchmark_pids()
        or _fact_test_pids()
    )


def resumable_runs() -> dict:
    """Unfinished runs with a checkpoint to go on from, newest first."""
    facts_by_sha: dict[str, str] | None = None
    rows = []
    for entry in reversed(_read_run_index()):
        if not isinstance(entry, dict) or entry.get("status") == "done":
            continue
        run_id = str(entry.get("id") or "")
        run_dir = _run_dir_from_resume(str(_runs_dir() / run_id)) if run_id else None
        if run_dir is None:
            continue
        stage = _run_stage(run_dir)
        if not stage:
            continue
        settings = _read_json_object(run_dir / RUN_SETTINGS_NAME)
        reason = ""
        if isinstance(settings, dict) and settings.get("weight_update") not in (
            "classic",
            "preserved",
        ):
            # Recorded before the choice existed, so resume stays on the exact solve
            # instead of the new-run default.
            settings = dict(settings)
            settings["weight_update"] = "classic"
        if settings is None:
            if facts_by_sha is None:
                facts_by_sha = _facts_by_sha()
            settings, reason = _derived_settings(run_dir, facts_by_sha)
        rows.append(
            {
                "id": run_id,
                "started": entry.get("started"),
                "status": entry.get("status"),
                "stage": stage,
                "settings": settings,
                "resumable": settings is not None,
                "reason": reason,
            }
        )
    return {"runs": rows, "busy": _job_busy()}


def resume_run(payload: dict) -> tuple[int, dict]:
    """Resume one listed run with its own settings plus the chosen overrides."""
    if not isinstance(payload, dict):
        return 400, {"error": "Expected a JSON object."}
    run_id = payload.get("id")
    match = next((row for row in resumable_runs()["runs"] if row["id"] == run_id), None)
    if match is None:
        return 404, {"error": "That run has nothing to resume."}
    if not match["resumable"]:
        return 400, {"error": f"Cannot resume {run_id}: {match['reason']}."}
    body = dict(match["settings"])
    for key in RESUME_OVERRIDES:
        if key in payload:
            body[key] = payload[key]
    body["resume"] = str(_runs_dir() / str(run_id))
    return start_run(body)


def _read_run_index() -> list:
    try:
        entries = json.loads((RESULTS_DIR / "runs" / "index.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return entries if isinstance(entries, list) else []


def _status_for(run_id: str) -> str | None:
    for entry in _read_run_index():
        if isinstance(entry, dict) and entry.get("id") == run_id:
            status = entry.get("status")
            return status if isinstance(status, str) else None
    return None


def _entry_started_ts(entry: dict) -> float | None:
    text = entry.get("started")
    if not isinstance(text, str):
        return None
    try:
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        return None


def _newest_run_dir(not_before: float | None) -> Path | None:
    """The newest run, when this launch created it and it is not already finished."""
    entries = _read_run_index()
    if not entries or not isinstance(entries[0], dict):
        return None
    entry = entries[0]
    if entry.get("status") in {"done", "stopped"}:
        return None
    started = _entry_started_ts(entry)
    if not_before is not None and started is not None and started < not_before - 5:
        return None
    run_id = entry.get("id")
    if not isinstance(run_id, str) or not run_id or "/" in run_id or "\\" in run_id:
        return None
    path = (_runs_dir() / run_id).resolve()
    try:
        path.relative_to(_runs_dir())
    except ValueError:
        return None
    if path.parent != _runs_dir() or not path.is_dir():
        return None
    return path


def _restart_target(payload: dict, started: float | None) -> tuple[Path | None, bool]:
    """Run directory to continue, and whether its bake plan is on disk."""
    run_dir = _run_dir_from_resume(payload.get("resume"))
    if run_dir is None:
        run_dir = _newest_run_dir(started)
    if run_dir is None:
        return None, False
    if _status_for(run_dir.name) in {"done", "stopped"}:
        return None, False
    return run_dir, (run_dir / "bake_plan.json").is_file()


def _save_watch(
    payload: dict, pid: int, fast_exits: int, restart_state: dict | None = None
) -> None:
    state = restart_state or {}
    _write_json(
        _watch_path(),
        {
            "auto": payload.get("auto_restart") is True,
            "payload": payload,
            "pid": pid,
            "started": time.time(),
            "fast_exits": fast_exits,
            "restarts": int(state.get("restarts") or 0),
            "stalls": int(state.get("stalls") or 0),
            "progress": state.get("progress"),
        },
    )


def _maybe_restart(watch: dict, returncode: int | None) -> None:
    """Start the bake again after the process exits on its own."""
    global _queued_fast_exits, _queued_restart_state
    if _user_stop or not isinstance(watch, dict):
        return
    payload = watch.get("payload")
    if not isinstance(payload, dict) or watch.get("auto") is False:
        _clear_watch()
        return
    try:
        started = float(watch.get("started"))
        elapsed = max(0.0, time.time() - started)
    except (TypeError, ValueError):
        started = None
        elapsed = FAST_EXIT_SECONDS
    try:
        fast_exits = int(watch.get("fast_exits") or 0)
    except (TypeError, ValueError):
        fast_exits = 0
    run_dir, has_plan = _restart_target(payload, started)
    if run_dir is None and payload.get("resume"):
        _clear_watch()
        return
    choice = restart_choice(
        returncode=returncode,
        user_stop=False,
        auto=True,
        has_plan=has_plan,
        elapsed=elapsed,
        fast_exits=fast_exits,
        has_run_dir=run_dir is not None,
    )
    if choice == "leave":
        if elapsed < FAST_EXIT_SECONDS and fast_exits + 1 >= MAX_FAST_EXITS:
            _append_run_log(
                "Bake stopped three times before it could get going. Leaving it stopped."
            )
        _clear_watch()
        return
    if elapsed < FAST_EXIT_SECONDS:
        fast_exits += 1
    else:
        fast_exits = 0
    progress = run_progress(run_dir)
    try:
        restarts = int(watch.get("restarts") or 0)
        stalls = int(watch.get("stalls") or 0)
    except (TypeError, ValueError):
        restarts, stalls = 0, 0
    restarts, stalls, give_up = restart_limit(
        restarts=restarts, stalls=stalls, before=watch.get("progress"), now=progress
    )
    if give_up:
        _append_run_log(give_up)
        _clear_watch()
        return
    if choice == "resume" and run_dir is not None:
        where = f"in {run_dir.name}"
        if not has_plan:
            where += f", reusing {progress[0] if progress else 0} saved cube cells"
    else:
        where = "from the start"
    code_text = "the process ended" if returncode is None else f"exit code {returncode}"
    note = f"Bake stopped ({code_text}). Starting it again {where}."
    deadline = time.time() + RESTART_PAUSE_SECONDS
    while time.time() < deadline:
        if _user_stop:
            return
        time.sleep(0.2)
    if _user_stop:
        return
    run_dir, has_plan = _restart_target(payload, started)
    if choice == "resume" and run_dir is None:
        _clear_watch()
        return
    with _run_lock:
        if _user_stop or _run_pids():
            return
        if _run_proc is not None and _run_proc.poll() is None:
            return
        _queued_fast_exits = fast_exits
        _queued_restart_state = {"restarts": restarts, "stalls": stalls, "progress": progress}
    restarted = dict(payload)
    # A watch file saved before the choice existed ran the exact solve, including
    # a restart that begins again from the top rather than --resume.
    if restarted.get("weight_update") in (None, ""):
        restarted["weight_update"] = "classic"
    restarted["auto_restart"] = True
    if choice == "resume" and run_dir is not None:
        restarted["resume"] = str(run_dir)
    else:
        restarted.pop("resume", None)
    code, body = start_run(restarted, append_logs=True, note=note)
    if code != 200 and code != 409:
        _clear_watch()
        _append_run_log(str(body.get("error") or "Could not restart the bake."))


def _append_run_log(line: str) -> None:
    try:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        with (RESULTS_DIR / "viz_run.log").open("a", encoding="utf-8") as handle:
            handle.write(line.rstrip() + "\n")
    except OSError:
        pass


def _watch_run(proc: subprocess.Popen, stdout, stderr) -> None:
    global _run_proc, _run_kind
    try:
        code = proc.wait()
    finally:
        stdout.close()
        stderr.close()
    with _run_lock:
        if _run_proc is proc:
            _run_proc = None
            _run_kind = None
        stopped = _user_stop
    if stopped:
        _clear_watch()
        return
    watch = _read_json_object(_watch_path())
    if code == 0 or not watch:
        _clear_watch()
        return
    _maybe_restart(watch, code)


def _watch_external(pids: list[int]) -> None:
    """Watch a bake this server did not launch, then start it again if it exits."""
    while any(_pid_alive(pid) for pid in pids):
        if _user_stop:
            return
        time.sleep(2)
    if _user_stop:
        return
    watch = _read_json_object(_watch_path())
    if not watch:
        return
    payload = watch.get("payload")
    run_dir, _has_plan = _restart_target(payload, None) if isinstance(payload, dict) else (None, False)
    if run_dir is not None and _status_for(run_dir.name) in {"done", "stopped"}:
        _clear_watch()
        return
    _maybe_restart(watch, None)


def recover_run() -> None:
    """After this server starts, keep watching a bake that is still going.

    A bake that died while the server was down is started again from its
    checkpoint when one was saved.
    """
    watch = _read_json_object(_watch_path())
    if not watch or watch.get("auto") is False:
        return
    pids = _run_pids()
    if pids:
        threading.Thread(target=_watch_external, args=(pids,), name="run-watch", daemon=True).start()
        return
    _maybe_restart(watch, None)


def layer_list_arg(value, n_layers: int | None = None) -> str | None:
    """CLI token for a list of layers. None unless it is a non-empty list of
    distinct integers from 0 to n_layers - 1 (0 or more when n_layers is unknown)."""
    if not isinstance(value, list) or not value:
        return None
    for layer in value:
        if type(layer) is not int or layer < 0:
            return None
        if n_layers is not None and layer >= n_layers:
            return None
    if len(set(value)) != len(value):
        return None
    return ",".join(str(layer) for layer in sorted(value))


def choose_weight_update(payload: dict) -> str:
    """Which solver a start request asks for.

    A new run that leaves the field out uses Preserved. A resume that never
    recorded a choice keeps the exact solve, so an in-progress bake does not
    switch solvers.
    """
    if "weight_update" in payload and payload.get("weight_update") not in (None, ""):
        return str(payload.get("weight_update"))
    if payload.get("resume") not in (None, ""):
        return "classic"
    return "preserved"


def start_run(
    payload: dict,
    *,
    append_logs: bool = False,
    note: str | None = None,
) -> tuple[int, dict]:
    global _run_proc, _run_kind, _user_stop, _queued_fast_exits, _queued_restart_state
    if not isinstance(payload, dict):
        return 400, {"error": "Expected a JSON object."}
    # Checked before the library files so an unknown mode is refused on its own.
    weight_update = choose_weight_update(payload)
    if weight_update not in ("classic", "preserved"):
        return 400, {"error": "Choose Current or Preserved for the weight update."}
    layer_order = payload.get("layer_order") or "up"
    if layer_order not in LAYER_ORDERS:
        return 400, {"error": "Choose bottom up or top down for the layer order."}
    facts = payload.get("facts")
    prompts = payload.get("prompts")
    donor = payload.get("donor")
    recipient = payload.get("recipient")
    passes = payload.get("passes", DEFAULT_PASSES)
    allowed_facts = {row["id"] for row in list_facts()}
    allowed_prompts = {row["id"] for row in list_prompts()}
    allowed_weights = {row["id"] for row in list_weights()}
    if facts not in allowed_facts:
        return 400, {"error": "Choose a questions file."}
    # Empty: Δ averages over the questions file's own hits.
    delta_facts = payload.get("delta_facts") or ""
    if delta_facts and delta_facts not in allowed_facts:
        return 400, {"error": "Choose the facts file Δ averages over."}
    if prompts not in allowed_prompts:
        return 400, {"error": "Choose a prompt library."}
    no_donor = donor in (None, "", "none")
    if (not no_donor and donor not in allowed_weights) or recipient not in allowed_weights:
        return 400, {"error": "Choose donor and recipient weights."}
    if delta_facts and not no_donor:
        return 400, {"error": "Averaging Δ over another file needs no donor."}
    if type(passes) is not int or not 1 <= passes <= MAX_PASSES:
        return 400, {"error": f"Choose between 1 and {MAX_PASSES} passes."}
    echo_layers = payload.get("echo_layers", list(DEFAULT_ECHO_LAYERS))
    recipient_n = model_n_layers(str(recipient))
    echo_arg = layer_list_arg(echo_layers, recipient_n)
    if echo_arg is None:
        return 400, {"error": "Choose at least one echo layer the recipient has."}
    recipient_layers = payload.get("recipient_layers", list(DEFAULT_RECIPIENT_LAYERS))
    recipient_arg = layer_list_arg(recipient_layers, recipient_n)
    if recipient_arg is None:
        return 400, {"error": "Choose at least one recipient layer the recipient has."}
    # write_layer and try_order from older pages and saved restarts are
    # ignored: the bake tries every cell and prompt, lowest layer first.
    echo_pool = payload.get("echo_pool", DEFAULT_ECHO_POOL)
    if echo_pool not in ECHO_POOLS:
        return 400, {"error": "Choose what the echo reads."}
    echo_scale = payload.get("echo_scale", 1)
    if type(echo_scale) not in (int, float) or float(echo_scale) not in ECHO_SCALES:
        return 400, {"error": "Choose an answer strength of 1, 1.5, 2 or 3."}
    auto_restart = payload.get("auto_restart", False)
    if not isinstance(auto_restart, bool):
        return 400, {"error": "Restart after a crash must be on or off."}
    batch_size = payload.get("batch_size", DEFAULT_BATCH_SIZE)
    if type(batch_size) is not int or batch_size not in BATCH_SIZE_CHOICES:
        return 400, {"error": "Choose a batch size of 72, 128, 192 or 256."}
    facts_path = FACTS_DIR / str(facts)
    prompts_path = PROMPTS_DIR / str(prompts)
    if not facts_path.is_file() or facts_path.parent != FACTS_DIR:
        return 400, {"error": "Choose a questions file."}
    if not prompts_path.is_file() or prompts_path.parent != PROMPTS_DIR:
        return 400, {"error": "Choose a prompt library."}

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    py = python_executable()
    command = [
        str(py),
        "-u",
        str(ROOT / "distill.py"),
        "--facts",
        str(facts_path),
        "--prompts",
        str(prompts_path),
        *(["--no-donor"] if no_donor else ["--donor", str(donor)]),
        "--recipient",
        str(recipient),
        "--passes",
        str(passes),
        "--echo-layers",
        echo_arg,
        "--recipient-layers",
        recipient_arg,
        "--echo-pool",
        echo_pool,
        "--echo-scale",
        f"{float(echo_scale):g}",
        "--weight-update",
        weight_update,
        "--layer-order",
        layer_order,
        *(["--delta-facts", str(FACTS_DIR / delta_facts)] if delta_facts else []),
        "--batch-size",
        str(batch_size),
    ]
    saved = {
        "facts": facts,
        "prompts": prompts,
        "donor": "none" if no_donor else donor,
        "recipient": str(recipient),
        "passes": passes,
        "echo_layers": list(echo_layers),
        "recipient_layers": list(recipient_layers),
        "echo_pool": echo_pool,
        "echo_scale": float(echo_scale),
        "weight_update": weight_update,
        "layer_order": layer_order,
        "batch_size": batch_size,
        "auto_restart": auto_restart,
    }
    if delta_facts:
        saved["delta_facts"] = delta_facts
    # Same command as a new run, plus --resume when the payload names a run directory.
    resume = payload.get("resume")
    if resume not in (None, ""):
        if not isinstance(resume, str) or not resume.strip():
            return 400, {"error": "Resume needs a run directory."}
        command.extend(["--resume", resume.strip()])
        saved["resume"] = resume.strip()
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    with _run_lock:
        if _run_proc is not None and _run_proc.poll() is None:
            return 409, {"error": "A run is already in progress."}
        if _run_pids() or _benchmark_pids() or _fact_test_pids():
            return 409, {"error": "A run is already in progress."}
        _user_stop = False
        fast_exits = 0 if _queued_fast_exits is None else _queued_fast_exits
        _queued_fast_exits = None
        restart_state = _queued_restart_state
        _queued_restart_state = None
        log_mode = "a" if append_logs else "w"
        stdout = (RESULTS_DIR / "viz_run.log").open(log_mode, encoding="utf-8")
        stderr = (RESULTS_DIR / "viz_run.err").open(log_mode, encoding="utf-8")
        if note:
            stdout.write("\n" + note.rstrip() + "\n")
            stdout.flush()
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PLATO_RUN_SETTINGS"] = json.dumps(
            {k: v for k, v in saved.items() if k not in ("resume", "auto_restart")}
        )
        try:
            proc = subprocess.Popen(
                command,
                cwd=str(ROOT),
                stdout=stdout,
                stderr=stderr,
                env=env,
                creationflags=flags,
                start_new_session=sys.platform != "win32",
            )
        except OSError:
            stdout.close()
            stderr.close()
            return 500, {"error": "Could not start the run."}
        _save_watch(saved, proc.pid, fast_exits, restart_state)
        _run_proc = proc
        _run_kind = "run"
        threading.Thread(target=_watch_run, args=(proc, stdout, stderr), daemon=True).start()
    # Only for a start from the dashboard. An auto-restart appends to the same
    # log, so a window that is still open keeps showing it.
    if not append_logs:
        open_run_console()
    return 200, {
        "ok": True,
        "pid": proc.pid,
        "auto_restart": auto_restart,
        "log_command": run_log_command(),
    }


def _kill_tree(pid: int) -> None:
    """End a process and its children at once, which frees its GPU memory."""
    if sys.platform == "win32":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True,
                timeout=20,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
        return
    import signal

    try:
        # Runs started by this server lead their own process group.
        if os.getpgid(pid) == pid:
            os.killpg(pid, signal.SIGKILL)
        else:
            os.kill(pid, signal.SIGKILL)
    except OSError:
        pass


def _mark_latest_running_stopped() -> str | None:
    """Mark the newest "running" entry in the run index as stopped.

    distill.py cannot do this itself after a hard kill. Also appends a
    "stopped" event to that run's log so the live view ends the run.
    """
    index_path = RESULTS_DIR / "runs" / "index.json"
    try:
        entries = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(entries, list):
        return None
    target = None
    for entry in reversed(entries):
        if isinstance(entry, dict) and entry.get("status") == "running":
            target = entry
            break
    if target is None:
        return None
    target["status"] = "stopped"
    tmp = index_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(index_path)
    events = str(target.get("events") or "").replace("\\", "/")
    if events:
        events_path = (RESULTS_DIR / events).resolve()
        try:
            events_path.relative_to(RESULTS_DIR.resolve())
            if events_path.is_file():
                with events_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"ts": time.time(), "type": "stopped"}) + "\n")
        except (OSError, ValueError):
            pass
    return target.get("id")


def _read_fact_tests_index() -> list:
    path = FACT_TESTS_DIR / "index.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return data if isinstance(data, list) else []


def _write_fact_tests_index(entries: list) -> None:
    FACT_TESTS_DIR.mkdir(parents=True, exist_ok=True)
    path = FACT_TESTS_DIR / "index.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _fact_test_dir(test_id: str) -> Path | None:
    if not isinstance(test_id, str) or not FACT_TEST_ID_RE.match(test_id):
        return None
    return FACT_TESTS_DIR / test_id


def _read_fact_result(test_id: str) -> dict | None:
    folder = _fact_test_dir(test_id)
    if folder is None:
        return None
    return _read_json_object(folder / "result.json")


def _finish_fact_test(test_id: str, code: int, user_stopped: bool) -> None:
    """Record how a fact test ended, unless the job already wrote that status."""
    folder = _fact_test_dir(test_id)
    if folder is None:
        return
    result = _read_fact_result(test_id) or {
        "id": test_id,
        "status": "running",
        "error": "",
        "activity": "",
        "models": [],
    }
    status = result.get("status")
    if user_stopped:
        new = "stopped"
    elif status in {"done", "error", "stopped"}:
        new = status
    elif code == 0:
        new = "done"
    else:
        new = "error"
    if status != new:
        result["status"] = new
        if new == "stopped":
            result["activity"] = "Stopped"
        _write_json(folder / "result.json", result)
    entries = _read_fact_tests_index()
    for entry in entries:
        if isinstance(entry, dict) and entry.get("id") == test_id:
            entry["status"] = new
    _write_fact_tests_index(entries)
    running = _read_json_object(FACT_TESTS_DIR / "running.json")
    if isinstance(running, dict) and running.get("id") == test_id:
        try:
            (FACT_TESTS_DIR / "running.json").unlink()
        except OSError:
            pass


def _reconcile_fact_tests() -> None:
    running = _read_json_object(FACT_TESTS_DIR / "running.json")
    if not isinstance(running, dict):
        return
    pid = running.get("pid")
    if isinstance(pid, int) and _pid_alive(pid):
        return
    _finish_fact_test(str(running.get("id") or ""), 1, False)


def _allocate_fact_test_id() -> str:
    FACT_TESTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    candidate = stamp
    suffix = 2
    while (FACT_TESTS_DIR / candidate).exists():
        candidate = f"{stamp}-{suffix}"
        suffix += 1
    return candidate


def _watch_fact(proc: subprocess.Popen, stdout, stderr, test_id: str) -> None:
    """Wait for a fact test. It is not started again if it exits."""
    global _run_proc, _run_kind
    try:
        code = proc.wait()
    finally:
        stdout.close()
        stderr.close()
    with _run_lock:
        if _run_proc is proc:
            _run_proc = None
            _run_kind = None
        stopped = _user_stop
    _finish_fact_test(test_id, 1 if code is None else code, stopped)


def fact_test_status() -> dict:
    running = _read_json_object(FACT_TESTS_DIR / "running.json")
    if not isinstance(running, dict):
        return {"running": None}
    pid = running.get("pid")
    child_alive = _run_proc is not None and _run_proc.poll() is None and _run_kind == "fact"
    if not (isinstance(pid, int) and _pid_alive(pid)) and not child_alive:
        _finish_fact_test(str(running.get("id") or ""), 1, False)
        return {"running": None}
    return {"running": running}


def tests_for_fact(fact_id: str) -> list[dict]:
    rows = []
    for entry in reversed(_read_fact_tests_index()):
        if not isinstance(entry, dict) or entry.get("fact_id") != fact_id:
            continue
        test_id = str(entry.get("id") or "")
        result = _read_fact_result(test_id)
        if result is None:
            result = {
                "id": test_id,
                "fact_id": fact_id,
                "status": entry.get("status") or "",
                "error": "",
                "activity": "",
                "models": [],
            }
        rows.append(result)
    return rows


def fact_page(fact_id: str) -> dict | None:
    fact = fact_index.fact_by_id(FACTS_DIR, fact_id)
    if fact is None:
        return None
    runs = fact_index.runs_for_fact(
        fact,
        _runs_dir(),
        _read_run_index(),
        FACT_INDEX_DIR,
    )
    return {"fact": fact, "runs": runs, "tests": tests_for_fact(fact_id)}


def start_fact_test(payload: dict) -> tuple[int, dict]:
    """Trial and, when asked, bake one fact on one or more local models."""
    global _run_proc, _run_kind, _user_stop
    if not isinstance(payload, dict):
        return 400, {"error": "Expected a JSON object."}
    wanted = payload.get("fact_id")
    if not isinstance(wanted, str):
        return 400, {"error": "Choose a fact."}
    fact = fact_index.fact_by_id(FACTS_DIR, wanted)
    if fact is None:
        return 400, {"error": "Choose a fact."}
    facts = payload.get("facts")
    if not isinstance(facts, str) or facts not in set(fact["files"]):
        return 400, {"error": "Choose a facts file that contains this fact."}
    prompts = payload.get("prompts")
    allowed_prompts = {row["id"] for row in list_prompts()}
    if prompts not in allowed_prompts:
        return 400, {"error": "Choose a prompt library."}
    recipients = payload.get("recipients")
    if not isinstance(recipients, list) or not recipients:
        return 400, {"error": "Choose at least one model."}
    allowed_weights = {row["id"] for row in list_weights()}
    for recipient in recipients:
        if not isinstance(recipient, str) or recipient not in allowed_weights:
            return 400, {"error": "Choose a model from the weights list."}
    echo_layers = payload.get("echo_layers")
    recipient_layers = payload.get("recipient_layers")
    for recipient in recipients:
        n_layers = model_n_layers(recipient)
        if layer_list_arg(echo_layers, n_layers) is None:
            return 400, {"error": "Choose at least one echo layer the model has."}
        if layer_list_arg(recipient_layers, n_layers) is None:
            return 400, {"error": "Choose at least one recipient layer the model has."}
    echo_arg = layer_list_arg(echo_layers)
    recipient_arg = layer_list_arg(recipient_layers)
    if echo_arg is None or recipient_arg is None:
        return 400, {"error": "Choose at least one echo layer and one recipient layer."}
    echo_pool = payload.get("echo_pool", DEFAULT_ECHO_POOL)
    if echo_pool not in ECHO_POOLS:
        return 400, {"error": "Choose what the echo reads."}
    echo_scale = payload.get("echo_scale", 1)
    if type(echo_scale) not in (int, float) or float(echo_scale) not in ECHO_SCALES:
        return 400, {"error": "Choose an answer strength of 1, 1.5, 2 or 3."}
    weight_update = payload.get("weight_update", "preserved")
    if weight_update not in ("classic", "preserved"):
        return 400, {"error": "Choose Current or Preserved for the weight update."}
    batch_size = payload.get("batch_size", DEFAULT_BATCH_SIZE)
    if type(batch_size) is not int or batch_size not in BATCH_SIZE_CHOICES:
        return 400, {"error": "Choose a batch size of 72, 128, 192 or 256."}
    trial = payload.get("trial", True)
    bake = payload.get("bake", False)
    if not isinstance(trial, bool) or not isinstance(bake, bool):
        return 400, {"error": "Trial and bake must be on or off."}
    if not trial and not bake:
        return 400, {"error": "Turn on a trial, a bake, or both."}
    if not (ROOT / "fact_test.py").is_file():
        return 500, {"error": "Could not start the fact test."}

    test_id = _allocate_fact_test_id()
    out_dir = FACT_TESTS_DIR / test_id
    command = [
        str(python_executable()),
        "-u",
        str(ROOT / "fact_test.py"),
        "--fact-id",
        fact["id"],
        "--relation",
        fact["relation"],
        "--subject",
        fact["subject"],
        "--answer",
        fact["answer"],
        "--facts",
        str(FACTS_DIR / facts),
        "--prompts",
        str(PROMPTS_DIR / prompts),
        "--recipients",
        *recipients,
        "--echo-layers",
        echo_arg,
        "--recipient-layers",
        recipient_arg,
        "--echo-pool",
        echo_pool,
        "--echo-scale",
        f"{float(echo_scale):g}",
        "--weight-update",
        weight_update,
        "--batch-size",
        str(batch_size),
        "--out",
        str(out_dir),
    ]
    if trial:
        command.append("--trial")
    if bake:
        command.append("--bake")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    with _run_lock:
        if _job_busy():
            return 409, {"error": "A run is already in progress."}
        out_dir.mkdir(parents=True, exist_ok=True)
        entries = _read_fact_tests_index()
        entries.append(
            {
                "id": test_id,
                "fact_id": fact["id"],
                "started": datetime.now().isoformat(timespec="seconds"),
                "status": "running",
                "result": f"fact-tests/{test_id}/result.json",
            }
        )
        _write_fact_tests_index(entries)
        stdout = (RESULTS_DIR / "viz_run.log").open("a", encoding="utf-8")
        stderr = (RESULTS_DIR / "viz_run.err").open("a", encoding="utf-8")
        stdout.write(f"\nFact test {test_id} · {fact['subject']} → {fact['answer']}\n")
        stdout.flush()
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        try:
            proc = subprocess.Popen(
                command,
                cwd=str(ROOT),
                stdout=stdout,
                stderr=stderr,
                env=env,
                creationflags=flags,
                start_new_session=sys.platform != "win32",
            )
        except OSError:
            stdout.close()
            stderr.close()
            _finish_fact_test(test_id, 1, False)
            return 500, {"error": "Could not start the fact test."}
        _user_stop = False
        _run_proc = proc
        _run_kind = "fact"
        _write_json(
            FACT_TESTS_DIR / "running.json",
            {"id": test_id, "pid": proc.pid, "fact_id": fact["id"]},
        )
        threading.Thread(
            target=_watch_fact,
            args=(proc, stdout, stderr, test_id),
            name="fact-test",
            daemon=True,
        ).start()
    return 200, {"ok": True, "id": test_id, "fact_id": fact["id"]}


def stop_run() -> tuple[int, dict]:
    """Stop the run or fact test in progress.

    A benchmark is left running. A fact test is not recorded as a stopped bake.
    """
    global _user_stop
    with _run_lock:
        pids: list[int] = []
        child = _run_proc
        kind = _run_kind
        child_alive = child is not None and child.poll() is None
        if child_alive and kind == "benchmark":
            return 409, {"error": "A benchmark is running, not a run."}
        smoke_pids = _run_pids()
        fact_pids = _fact_test_pids()
        stopping_fact = (child_alive and kind == "fact") or (
            bool(fact_pids) and not smoke_pids and not (child_alive and kind == "run")
        )
        if child_alive and kind in {"run", "fact"}:
            pids.append(child.pid)
        for pid in fact_pids if stopping_fact else smoke_pids:
            if pid not in pids:
                pids.append(pid)
        # Set this even when the process has already exited, so a restart
        # that is waiting out the pause does not launch another bake.
        _user_stop = True
        for pid in pids:
            _kill_tree(pid)
        if child is not None and child.pid in pids:
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                child.kill()
        # The child is checked through its Popen. On Windows its open handle
        # keeps OpenProcess working after exit, so _pid_alive would say alive.
        others = [pid for pid in pids if child is None or pid != child.pid]
        deadline = time.time() + 10
        while time.time() < deadline and any(_pid_alive(pid) for pid in others):
            time.sleep(0.2)
        child_still = child is not None and child.pid in pids and child.poll() is None
        if child_still or any(_pid_alive(pid) for pid in others):
            return 500, {"error": "The run did not stop."}
        if stopping_fact:
            running = _read_json_object(FACT_TESTS_DIR / "running.json")
            test_id = str(running.get("id") or "") if isinstance(running, dict) else ""
            _finish_fact_test(test_id, 1, True)
            run_id = test_id or None
        else:
            _clear_watch()
            run_id = _mark_latest_running_stopped()
    if not pids and run_id is None:
        return 409, {"error": "No run is in progress."}
    return 200, {"ok": True, "id": run_id, "stopped": len(pids)}



RUN_ID_RE = re.compile(r"^[0-9A-Za-z][0-9A-Za-z_.-]*$")


def run_edits_compact(run_id: str) -> tuple[int, dict | str]:
    """GET /api/runs/<id>/edits.json: every edit as one compact array (edit_log.to_compact)."""
    import edit_log

    if not RUN_ID_RE.match(run_id or "") or ".." in run_id:
        return 404, {"error": "No run with that id."}
    path = RESULTS_DIR / "runs" / run_id / edit_log.EDIT_FILE
    if not path.is_file():
        return 404, {"error": "This run has no edits file."}
    try:
        return 200, edit_log.compact_json(edit_log.EditFile.read(path))
    except Exception as exc:  # noqa: BLE001
        return 500, {"error": str(exc)}


def run_edits(run_id: str) -> tuple[int, dict]:
    """GET /api/runs/<id>/edits: the run's edits.safetensors as an ordered list."""
    import edit_log

    if not RUN_ID_RE.match(run_id or "") or ".." in run_id:
        return 404, {"error": "No run with that id."}
    run_dir = RESULTS_DIR / "runs" / run_id
    if not run_dir.is_dir():
        return 404, {"error": "No run with that id."}
    path = run_dir / edit_log.EDIT_FILE
    if not path.is_file():
        return 200, {"run_id": run_id, "exists": False, "passes": []}
    try:
        listed = edit_log.listing(edit_log.read_ops(path))
    except Exception as exc:  # noqa: BLE001 - a half-written file reads again next poll
        return 200, {"run_id": run_id, "exists": True, "error": str(exc), "passes": []}
    return 200, {"run_id": run_id, "exists": True, "file": edit_log.EDIT_FILE,
                 "bytes": path.stat().st_size, **listed}

class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def _send_json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _results_jsonl(self, url_path: str) -> Path | None:
        if not url_path.startswith("/library/results/") or not url_path.endswith(".jsonl"):
            return None
        candidate = (ROOT / unquote(url_path).lstrip("/")).resolve()
        try:
            candidate.relative_to(RESULTS_DIR.resolve())
        except ValueError:
            return None
        if not candidate.is_file():
            return None
        return candidate

    def _send_jsonl_range(self, url_path: str, range_header: str) -> bool:
        """Send at most RANGE_BYTES of an events log. False if this is not a range read."""
        match = _RANGE_RE.match(range_header.strip())
        if match is None:
            return False
        path = self._results_jsonl(url_path)
        if path is None:
            return False
        start = int(match.group(1))
        size = path.stat().st_size
        if start >= size:
            # The dashboard polls a byte past the last read. EOF is normal
            # while a run is idle, so answer 204 instead of 416 — the browser
            # logs every 416 even when the client handles it. 416 stays for a
            # range that begins past the end (a replaced or shortened log).
            if start == size:
                self.send_response(204)
            else:
                self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            return True
        requested = match.group(2)
        if requested:
            end = int(requested)
        else:
            end = start + RANGE_BYTES - 1
        end = min(end, start + RANGE_BYTES - 1, size - 1)
        length = end - start + 1
        self.send_response(206)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(length))
        self.end_headers()
        with path.open("rb") as handle:
            handle.seek(start)
            remaining = length
            while remaining:
                chunk = handle.read(min(65536, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)
        return True

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/run-options":
            self._send_json(200, run_options())
            return
        if path == "/api/benchmark-options":
            self._send_json(200, benchmark_options())
            return
        if path == "/api/benchmark-status":
            self._send_json(200, benchmark_status())
            return
        if path == "/api/resumable":
            self._send_json(200, resumable_runs())
            return
        if path == "/api/facts":
            self._send_json(200, {"facts": fact_index.catalog(FACTS_DIR)})
            return
        if path == "/api/fact-test-status":
            self._send_json(200, fact_test_status())
            return
        if path.startswith("/api/facts/"):
            fact_id = path[len("/api/facts/") :]
            if "/" in fact_id or not fact_index.FACT_ID_RE.match(fact_id):
                self.send_error(404, "Not found")
                return
            page = fact_page(fact_id)
            if page is None:
                self._send_json(404, {"error": "No fact with that id."})
                return
            self._send_json(200, page)
            return
        if path.startswith("/api/runs/") and path.endswith("/edits.json"):
            run_id = path[len("/api/runs/") : -len("/edits.json")]
            status, payload = run_edits_compact(run_id)
            if isinstance(payload, dict):
                self._send_json(status, payload)
                return
            body = payload.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Disposition", f'attachment; filename="{run_id}-edits.json"')
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path.startswith("/api/runs/") and path.endswith("/edits"):
            run_id = path[len("/api/runs/") : -len("/edits")]
            status, payload = run_edits(run_id)
            self._send_json(status, payload)
            return
        if path.startswith("/api/fact-tests/"):
            test_id = path[len("/api/fact-tests/") :]
            result = _read_fact_result(test_id)
            if result is None:
                self._send_json(404, {"error": "No fact test with that id."})
                return
            self._send_json(200, result)
            return
        range_header = self.headers.get("Range")
        if range_header and self._send_jsonl_range(path, range_header):
            return
        if path == "/":
            self.path = "/index.html"
        if any(path.startswith(prefix) for prefix in BLOCKED_PREFIXES):
            self.send_error(404, "Not found")
            return
        return super().do_GET()

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/runs/stop":
            code, body = stop_run()
            self._send_json(code, body)
            return
        if path == "/api/runs/console":
            opened = open_run_console()
            self._send_json(200, {"ok": True, "opened": opened, "log_command": run_log_command()})
            return
        if path not in {"/api/runs", "/api/runs/resume", "/api/benchmarks", "/api/fact-tests"}:
            self.send_error(404, "Not found")
            return
        try:
            length = int(self.headers.get("Content-Length", "0") or "0")
        except ValueError:
            self._send_json(400, {"error": "Expected JSON."})
            return
        if length < 0 or length > 8192:
            self._send_json(400, {"error": "Request is too large."})
            return
        raw = self.rfile.read(length) if length else b""
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, {"error": "Expected JSON."})
            return
        if path == "/api/runs":
            code, body = start_run(payload)
        elif path == "/api/runs/resume":
            code, body = resume_run(payload)
        elif path == "/api/fact-tests":
            code, body = start_fact_test(payload)
        else:
            code, body = start_benchmark(payload)
        self._send_json(code, body)

    def end_headers(self):
        path = self.path.split("?", 1)[0]
        if (
            path.startswith("/library/results/")
            or path.startswith("/results/")
            or path.startswith("/api/")
            or path.endswith(".jsonl")
            or path.endswith(".json")
        ):
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Pragma", "no-cache")
        else:
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.log_date_time_string(), fmt % args))


def main() -> None:
    p = argparse.ArgumentParser(description="Serve the Plato's Distillery dashboard on localhost")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        raise SystemExit("Refusing to bind off localhost.")
    _reconcile_running()
    _reconcile_fact_tests()
    recover_run()
    threading.Thread(target=cuda_available, name="cuda-probe", daemon=True).start()
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Plato's Distillery dashboard: http://{args.host}:{args.port}/", flush=True)
    print(f"Serving {ROOT} (localhost only). Ctrl+C to stop.", flush=True)
    print(
        "Run API: GET /api/run-options  POST /api/runs  POST /api/runs/stop  "
        "GET /api/benchmark-options  POST /api/benchmarks  "
        "GET /api/facts  POST /api/fact-tests",
        flush=True,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)


if __name__ == "__main__":
    main()
