# Phase 2 manual model gate

This controller replaces the automatic Phase 2 queue. It runs **one 500-label model per invocation** and exits. It never restarts a failed runner or starts the next model.

Supported models are `ths` (after H-U) and `hdtd` (after T-HS). Later models remain blocked until their own validators are implemented and tested. The historical `PHASE2_SUPERVISOR_STATE.json` is not used; the new state is `PHASE2_MANUAL_SUPERVISOR_STATE.json`.

## Checks before execution

1. Recompute the previous model's 15-fold OOF, checkpoint identity, targets, and source cache integrity. H-U additionally requires 60 point-teacher archives.
2. Verify all 71 frozen clean data hashes, the clean UVR weight and provenance, 15 fused caches, and existing output folders. Reject incomplete output folders.
3. Parse training script defaults and confirm the frozen 3200-step, batch-16, learning-rate, weight-decay, layer-decay, 96-step readout and UVR path.
4. Require `model_gates/<previous>_500_AUDIT.json` and `model_gates/<model>_500_PREFLIGHT.json` with PASS and the expected model/budget/commit. Verify their hashes against an explicit `PHASE2_USER_RELEASE.json`.
5. Require the preflight record's script, runner, dataset manifest and UVR weight hashes to match current files. Reject an already consumed release and any active model runner or trainer.

A release record is created **only after the user explicitly authorizes that model**. The supervisor does not create or update it.

## Operations

- Read-only inspection: `python tools/phase2_supervisor.py --model hdtd`
- After audit, preflight and explicit user release: `python tools/phase2_supervisor.py --model hdtd --execute`

Keep `m1_v2_final/SUPERVISOR_STOP` in place to disable the old automatic queue. A `MAINTENANCE` marker blocks new manual runs. The model runner still uses the global GPU lock. This controller writes only its own state and log, waits for the single runner, audits all 15 units after success, writes a SHA256-bound model audit JSON, checks the next supported model, and stops in `COMPLETE_WAIT_USER` or a failure state.

The user canceled periodic Codex monitoring. This controller writes a reportable state file; it does not send messages. Review the state and audit report before authorizing another model.
