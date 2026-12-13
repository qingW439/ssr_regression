#!/usr/bin/env python3
"""CPU-only tests for unit-level resume/attempt state. No model training."""
import json
import tempfile
from pathlib import Path

from task_state import run_task, TaskState, COMPLETE, FAILED, INCOMPLETE


def main():
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        out = work / "out.txt"
        log = work / "run.log"
        calls = {"n": 0}

        def action():
            calls["n"] += 1
            with log.open("x") as f:
                f.write("attempt\n")
            out.write_text("valid\n")

        def validate():
            if out.read_text() != "valid\n":
                raise ValueError("invalid artifact")

        assert run_task(work, "u", [out, log], log, action, validate) == "complete"
        assert calls["n"] == 1
        assert run_task(work, "u", [out, log], log, action, validate) == "skipped"
        assert calls["n"] == 1, "completed task was executed again"

        # A failing action is FAILED; a retry gets a new attempt and preserves the old one.
        out.unlink()
        log.unlink()
        bad_calls = {"n": 0}

        def fail_once():
            bad_calls["n"] += 1
            log.write_text("bad\n")
            out.write_text("partial\n")
            raise RuntimeError("simulated interruption")

        try:
            run_task(work, "bad", [out, log], log, fail_once, validate)
            raise AssertionError("failure was not propagated")
        except RuntimeError:
            pass
        state = TaskState(work, "bad")
        assert state.status == FAILED
        assert run_task(work, "bad", [out, log], log, action, validate) == "complete"
        assert bad_calls["n"] == 1
        assert (work / ".attempts" / "bad").is_dir(), "attempt archive missing"

        # A validation failure is INCOMPLETE, not COMPLETE.
        out2 = work / "bad2.txt"
        log2 = work / "bad2.log"

        def bad_action():
            log2.write_text("run\n")
            out2.write_text("invalid\n")

        def bad_validate():
            raise ValueError("reject invalid artifact")

        try:
            run_task(work, "bad2", [out2, log2], log2, bad_action, bad_validate)
            raise AssertionError("validation failure was not propagated")
        except ValueError:
            pass
        assert TaskState(work, "bad2").status == INCOMPLETE

        # A live RUNNING task cannot be started concurrently.
        s = TaskState(work, "live")
        s.save(status="RUNNING", pid=__import__("os").getpid(), attempt=1)
        try:
            run_task(work, "live", [work / "live.txt"], work / "live.log", action, validate)
            raise AssertionError("live RUNNING task was not refused")
        except RuntimeError:
            pass

    print("PASS task_state normal/complete/skip")
    print("PASS task_state failure/retry/attempt archive")
    print("PASS task_state invalid artifact -> INCOMPLETE")
    print("PASS task_state live RUNNING refusal")


if __name__ == "__main__":
    main()
