"""Append-only migrated accounting: 60-hour plan, 65-hour absolute ceiling."""
from __future__ import annotations

from copy import deepcopy
import fcntl
import math
import os
from pathlib import Path
import signal
import subprocess
import time
import uuid

from ..io import digest, file_digest, read_json, write_json

PLAN_S = 60 * 3600
HARD_S = 65 * 3600
VALIDATION_S = 5400


def allocations(history_s):
    remaining = {"efficiency_validation": VALIDATION_S, "calibration": 3.5*3600,
                 "main": 41.5*3600, "stability": 3600, "analysis": 4*3600,
                 "overrun": HARD_S - PLAN_S}
    remaining["contingency"] = PLAN_S - history_s - sum(
        value for key, value in remaining.items() if key != "overrun")
    if remaining["contingency"] < 0:
        raise ValueError("Carried history exceeds the approved planning allocation")
    return remaining


def finite_nonnegative(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def validate(state):
    if (state["schema_version"], state["planning_target_s"], state["hard_cap_s"]) != (2, PLAN_S, HARD_S):
        raise ValueError("The approved 60/65-hour ceilings changed")
    provenance = state["migration"]
    source = Path(provenance["source_path"])
    if file_digest(source) != provenance["source_sha256"]:
        raise ValueError("Legacy ledger changed; reconcile spending before any new session")
    old = read_json(source)
    n = provenance["history_session_count"]
    history = state["sessions"][:n]
    if (history != old["sessions"] or len(history) != n
            or digest(history) != provenance["history_sessions_sha256"]):
        raise ValueError("Carried historical sessions changed")
    if any(s["status"] != "finished" for s in history):
        raise ValueError("Unclosed legacy session")
    if any(not finite_nonnegative(s["charged_s"]) for s in state["sessions"]):
        raise ValueError("Invalid charged time")
    history_s = sum(s["charged_s"] for s in history)
    if state["scope_caps_s"] != allocations(history_s):
        raise ValueError("Approved scope allocations changed")
    ids = []
    for session in state["sessions"][n:]:
        ids.append(session["session_id"])
        if (session["scope_id"] not in state["scope_caps_s"]
                or session["status"] not in ("active", "finished")
                or not finite_nonnegative(session["reserved_s"])
                or (session["status"] == "active" and session["charged_s"] != session["reserved_s"])):
            raise ValueError("Malformed new session")
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate accounting session")
    return state


def migrate(source, destination):
    """Idempotent creation only; never overwrite either ledger or old sessions."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.with_suffix(".lock").open("a") as new_lock, source.with_suffix(".lock").open("a") as old_lock:
        fcntl.flock(new_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(old_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if destination.exists():
            state = validate(read_json(destination))
            if state["migration"]["source_path"] != str(source):
                raise ValueError("Migration source differs")
            return state
        old = read_json(source)
        if old.get("schema_version") != 1 or old.get("project_cap_s") != 144000:
            raise ValueError("Unexpected legacy ledger")
        if any(s["status"] != "finished" for s in old["sessions"]):
            raise ValueError("Unclosed legacy session; reservation stays charged")
        if any(not finite_nonnegative(s["charged_s"]) for s in old["sessions"]):
            raise ValueError("Invalid historical charge")
        state = {"schema_version": 2, "planning_target_s": PLAN_S, "hard_cap_s": HARD_S,
                 "scope_caps_s": allocations(sum(s["charged_s"] for s in old["sessions"])),
                 "migration": {"source_path": str(source), "source_sha256": file_digest(source),
                               "history_session_count": len(old["sessions"]),
                               "history_sessions_sha256": digest(old["sessions"])},
                 "sessions": deepcopy(old["sessions"])}
        validate(state)
        write_json(destination, state)
        return state


def summary(path):
    state = validate(read_json(path))
    used = sum(s["charged_s"] for s in state["sessions"])
    n = state["migration"]["history_session_count"]
    new = state["sessions"][n:]
    return {"planning_target_s": PLAN_S, "hard_cap_s": HARD_S, "charged_s": used,
            "carried_s": sum(s["charged_s"] for s in state["sessions"][:n]),
            "remaining_to_plan_s": max(0., PLAN_S-used),
            "remaining_to_hard_cap_s": max(0., HARD_S-used), "plan_exceeded": used > PLAN_S,
            "hard_cap_exceeded": used > HARD_S,
            "active_reservations": sum(s["status"] == "active" for s in new),
            "scope_remaining_s": {scope: max(0., cap-sum(s["charged_s"] for s in new if s["scope_id"] == scope))
                                  for scope, cap in state["scope_caps_s"].items()}}


class BudgetSession:
    """Durably reserve before launch; failed/abandoned work never becomes free."""

    def __init__(self, ledger, scope, requested_s, purpose):
        self.path, self.scope = Path(ledger), scope
        self.requested_s, self.purpose = requested_s, purpose
        self.locks = []

    def _release(self):
        for lock in reversed(self.locks):
            lock.close()
        self.locks = []

    def __enter__(self):
        try:
            lock = self.path.with_suffix(".lock").open("a")
            self.locks.append(lock)
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            state = read_json(self.path)
            old_lock = Path(state["migration"]["source_path"]).with_suffix(".lock").open("a")
            self.locks.append(old_lock)
            fcntl.flock(old_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.state = validate(state)
            if not finite_nonnegative(self.requested_s) or self.requested_s == 0:
                raise ValueError("Session request must be finite and positive")
            if any(s["status"] == "active" for s in state["sessions"]):
                raise ValueError("Unclosed session; full reservation stays charged until reconciliation")
            status = summary(self.path)
            self.allowance = min(self.requested_s, status["remaining_to_hard_cap_s"],
                                 status["scope_remaining_s"][self.scope])
            if self.allowance <= 0:
                raise ValueError("No positive budget remains")
            self.start = time.monotonic()
            self.session_id = uuid.uuid4().hex
            self.row = {"session_id": self.session_id, "scope_id": self.scope,
                        "category": self.scope, "status": "active", "purpose": self.purpose,
                        "reserved_s": self.allowance, "charged_s": self.allowance,
                        "pid": os.getpid(), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            state["sessions"].append(self.row)
            write_json(self.path, state)
            return self
        except BaseException:
            self._release()
            raise

    def __exit__(self, kind, value, traceback):
        try:
            elapsed = max(0., time.monotonic()-self.start)
            # Never clip an actual overrun to make the ledger appear compliant.
            self.row.update(status="finished", charged_s=elapsed,
                            outcome="failed" if kind else "finished",
                            reservation_overrun_s=max(0., elapsed-self.allowance))
            write_json(self.path, self.state)
        finally:
            self._release()


def bounded_child(command, *, deadline, cwd, env):
    """Stop the whole worker group before the reserved wall allowance expires."""
    if not math.isfinite(deadline) or time.monotonic() >= deadline:
        raise ValueError("Expired worker deadline")
    child = subprocess.Popen(command, cwd=cwd, env=env, start_new_session=True)
    stopped = False
    try:
        child.wait(timeout=max(.001, deadline-time.monotonic()))
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        stopped = True
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=5)
    if child.returncode and not stopped:
        raise RuntimeError(f"Worker exited {child.returncode}; elapsed time remains charged")
    return {"watchdog_or_interrupt_stop": stopped, "returncode": child.returncode}
