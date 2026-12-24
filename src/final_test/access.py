"""Access logs and the folder lock of final-test runs and E4 2026 analyses.

Each log is a JSON-lines file that is only appended to. Every line names its event and the SHA-256 of the release
integrity record (B) and of the sealed reproduction record (D) it was written under; a folder never mixes two B/D pairs.

Runner log (`final_test_access.log` in the runner output folder), one config hash per run:
  access     written before any 2026 value is read; it is permanent
  completed  predictions and manifest published (their SHA-256 are in the line)
  failed     the run stopped after access; the reason is in the line
A config with only an access line is unfinished: still running, or stopped without a trace (manual inspection: was the
process stopped? are there `.incomplete` files?). Any line for a config blocks a second run of that config. A failed or
unfinished config does not block other configs.

E4 log (`e4_2026_access.log` in the E4 output folder), one analysis id per analysis:
  access, then accepted | not_accepted | failed.

The folder lock (`.final_test.lock`, created with O_CREAT | O_EXCL) guards the short critical sections: re-reading a log,
appending to it and appending to runs.csv. A busy lock is waited for a bounded time; a lock that stays is never
deleted automatically (it may belong to a running process).
"""
import json
import os
import platform
import sys
import time
from contextlib import contextmanager
from datetime import datetime

from .integrity import FinalTestIntegrityError

RUNNER_LOG = "final_test_access.log"
E4_LOG = "e4_2026_access.log"
LOCK_FILE = ".final_test.lock"
LOCK_WAIT_SECONDS = 30.0
RUNNER_EVENTS = ("access", "completed", "failed")
E4_EVENTS = ("access", "accepted", "not_accepted", "failed")


def _fail(msg):
    raise FinalTestIntegrityError(msg)


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


@contextmanager
def folder_lock(folder, wait=None):
    """Hold `<folder>/.final_test.lock` for a short critical section; wait at most `wait` seconds for it (default
    LOCK_WAIT_SECONDS)."""
    wait = LOCK_WAIT_SECONDS if wait is None else wait
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, LOCK_FILE)
    deadline = time.monotonic() + wait
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                try:
                    holder = open(path, encoding="utf-8").read().strip()
                except OSError:
                    holder = "(unreadable)"
                _fail(f"the folder lock {path} is still held after {wait:g} s: {holder}. It is not removed "
                      "automatically. Check (i) whether that process is still running, (ii) the last line of the "
                      "access log and any .incomplete files; only then remove the lock by hand.")
            time.sleep(0.05)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({"pid": os.getpid(), "host": platform.node(), "started": now(), "command": " ".join(sys.argv)[:300]}, f)
    try:
        yield
    finally:
        os.remove(path)


def read_log(path, events):
    """Lines of an access log (an absent file has none). A line that is not a JSON object with a known event stops."""
    if not os.path.exists(path):
        return []
    lines = []
    with open(path, encoding="utf-8") as f:
        for i, text in enumerate(f, 1):
            if not text.strip():
                _fail(f"{path}: line {i} is empty")
            try:
                line = json.loads(text)
            except ValueError:
                _fail(f"{path}: line {i} is not valid JSON")
            if not isinstance(line, dict) or line.get("event") not in events:
                _fail(f"{path}: line {i} has no known event (an archived or foreign log cannot be continued)")
            lines.append(line)
    return lines


def append_line(path, line):
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _check_records(lines, path, b_sha, d_sha):
    for i, line in enumerate(lines, 1):
        if line.get("integrity_record_sha256") != b_sha or line.get("reproduction_record_sha256") != d_sha:
            _fail(f"{path}: line {i} was written under another release integrity or reproduction record; use a "
                  "new output folder for this run root")


def runner_states(lines, path, b_sha, d_sha):
    """{config_hash: {"state": unfinished|completed|failed, "experiment_id", "access", "end"}} of a runner log."""
    _check_records(lines, path, b_sha, d_sha)
    states = {}
    for i, line in enumerate(lines, 1):
        chash, eid = line.get("config_hash"), line.get("experiment_id")
        if line["event"] == "access":
            if chash in states:
                _fail(f"{path}: line {i} is a second access line for config {chash}")
            states[chash] = {"state": "unfinished", "experiment_id": eid, "access": line, "end": None}
        else:
            s = states.get(chash)
            if s is None or s["end"] is not None or s["experiment_id"] != eid:
                _fail(f"{path}: line {i} ({line['event']}) does not follow a single access line of config {chash}")
            s["state"], s["end"] = line["event"], line
    return states


def e4_states(lines, path, b_sha, d_sha):
    """{analysis_id: {"state": unfinished|accepted|not_accepted|failed, "access", "end"}} of an E4 log."""
    _check_records(lines, path, b_sha, d_sha)
    states = {}
    for i, line in enumerate(lines, 1):
        aid = line.get("analysis_id")
        if line["event"] == "access":
            if aid in states:
                _fail(f"{path}: line {i} is a second access line for analysis {aid}")
            states[aid] = {"state": "unfinished", "access": line, "end": None}
        else:
            s = states.get(aid)
            if s is None or s["end"] is not None:
                _fail(f"{path}: line {i} ({line['event']}) does not follow a single access line of analysis {aid}")
            s["state"], s["end"] = line["event"], line
    return states
