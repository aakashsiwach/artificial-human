# Production Deployment, Durability & Recovery Runbook

This runbook documents how Artificial Human is deployed across Vercel (UI) and Render (API), how opt-in SQLite durability and backups operate cleanly alongside the RAM-first organism design, and the verified status of the 48-item production-readiness audit.

## 1. Deployment Architecture

- **Frontend (`monitor/` on Vercel):**
  - Static HTML/CSS/JS served directly from `monitor/` with `vercel.json`.
  - `vercel.json` configures `ignoreCommand` so non-UI backend/test commits skip unnecessary Vercel rebuilds, conserving Hobby build quota.
- **Backend (`src/artificial_human/api.py` on Render):**
  - Configured via `render.yaml` (`autoDeployTrigger: "off"` so GitHub Actions `.github/workflows/deploy-render.yml` deploys only after CI checks pass).
  - Verify live deployment state via `GET /health`:
    ```json
    {
      "status": "ok",
      "service": "artificial-human",
      "commit": "<git-sha>",
      "checks": {"runtime": "ok", "runtime_state": "running", "account_store": "ok"}
    }
    ```
  - Query `GET /monitor/durability` to inspect disk mount, encryption-key readiness, session secret strength, memory backend mode, and proposal-store path.

## 2. Required Production Environment Variables

Configure these secrets in the Render service dashboard (never commit secrets to git):

- `ARTIFICIAL_HUMAN_AUTH_PASSWORD_HASH` — scrypt/PBKDF2 password hash for owner login.
- `ARTIFICIAL_HUMAN_AUTH_SESSION_SECRET` — `>= 32` random characters signing auth cookies.
- `ARTIFICIAL_HUMAN_ACCOUNT_ENCRYPTION_KEY` — `>= 32` random characters encrypting stored provider keys (`fernet` / HKDF key derivation). Rotating this key invalidates existing encrypted user provider keys until re-saved.
- `ARTIFICIAL_HUMAN_OWNER_PASSKEY_JSON` — optional JSON WebAuthn credential allowing cross-device Face ID / passkey verification for the owner account.
- `ARTIFICIAL_HUMAN_GITHUB_TOKEN` & `ARTIFICIAL_HUMAN_GITHUB_REPOSITORY` — fine-grained token (`Contents: write`, `Pull requests: write`) enabling the owner-approved self-learning PR pipeline.

## 3. Persistent Disk & Opt-In Durability

The default organism runtime intentionally operates **RAM-only** (`storage_mode = volatile`). When deploying a stateful multi-user instance on Render with an attached Persistent Disk mounted at `/var/data`:

```text
ARTIFICIAL_HUMAN_PERSISTENT_VOLUME=/var/data
ARTIFICIAL_HUMAN_MEMORY_BACKEND=sqlite
ARTIFICIAL_HUMAN_DB_PATH=/var/data/organism.sqlite3
ARTIFICIAL_HUMAN_ACCOUNT_DB_PATH=/var/data/accounts.sqlite3
ARTIFICIAL_HUMAN_PROPOSAL_STORE_PATH=/var/data/learning_proposals.json
```

> **Note:** On Render Free tier, persistent disks are unavailable; container restarts wipe ephemeral storage unless you upgrade to a Starter+ disk plan or supply an external encrypted volume.

## 4. Backup & Recovery Procedure

### Online SQLite Backup (Zero-Lock Snapshot)
Never copy live SQLite files with plain `cp` while writes are occurring; use SQLite's online `.backup()` API:

```python
import sqlite3
from pathlib import Path

def backup_sqlite(src: Path, dst: Path) -> None:
    with sqlite3.connect(src) as s, sqlite3.connect(dst) as d:
        s.backup(d)
```

Verify any backup by mounting it into a staging instance with the **same** `ARTIFICIAL_HUMAN_ACCOUNT_ENCRYPTION_KEY` and checking `/health` + `/monitor/durability`.

### Runtime Recovery
If the continuous runtime pauses or accumulates backpressure, call `POST /runtime/recover` (authenticated operator/owner session) to resume the `ContinuousRuntime` and `OrganismLoop` cleanly without discarding in-memory state or persisted accounts, then verify `GET /health` returns `"status": "ok"`.

## 5. Honest Audit Status Matrix (Items 1–48)

| Category | Items | Status | Notes & Evidence |
| --- | --- | --- | --- |
| **P0 Production** | #1 Vercel rate-limit mitigation | Code ready | `vercel.json` `ignoreCommand` skips non-UI pushes; external Vercel Hobby quota resets on platform cadence. |
| | #2–#3 Deploy verification | Workflow ready | `deploy-render.yml` runs post-CI; confirm live `/health` commit hash matches `HEAD` after CI completes. |
| | #4 Auth & endpoints | Verified | Session cookies, PBKDF2/scrypt, passkey `/auth/passkey/*`, multi-user provider isolation tested in `test_auth.py` & `test_production_readiness_checklist.py`. |
| | #5–#6 Error handling, logging, health & recovery | Verified | Safe `500` JSON exception handler (no stack trace/secret leaks), structured logging, enhanced `/health` `checks`, `POST /runtime/recover`. |
| | #7 Env & encryption readiness | Operator + Verified | Encryption & key-rotation checks verified in `test_learning_pr_and_durability.py`; Render secrets must be entered in host dashboard. |
| **P1 Core Brain** | #8–#15 144-neuron multi-region, 10% budget, motor decoder & benchmark | Verified | `MultiRegionSubstrate`, `ActivityBudgetController` (10% rolling target + adaptive recruitment), `MotorSpikeDecoder`, `benchmark_accuracy_vs_activity` (10% efficiency `22.43` vs 100% `9.55`). |
| **P1 Sensory** | #16–#21 Camera, microphone, ASR transcript & end-to-end tests | Verified | Browser-local `4x4` luminance + WebAudio numeric stats (`POST /perception/features`) and on-device Web Speech transcript + prosody (`POST /perception/transcript`) under `sensory_perception` consent; raw media upload blocked. |
| **P1 Learning & Memory** | #22–#28 Self-learning PRs, persistent proposals, STDP, held-out & memory tests | Verified | `LearningProposalRegistry` JSON persistence, `approve()`, `test_learning_pr_and_durability.py`, SQLite backup/recovery tested in `test_production_readiness_checklist.py`. Live GitHub PR creation uses owner PAT when configured. |
| **P1 Autonomous Behaviour** | #29–#34 Attention, prediction, goal curriculum & safety controls | Verified | `run_unattended_goal_curriculum` (240 ticks across 3 goals), safe action bounds `{-1,0,1}`, owner approval gate before any code PR. |
| **P2 UX & Control Room** | #35–#40 Dashboard, neural UI, region bars, learning monitor, multi-provider & sessions | Verified | Control Room `#brain-view` (`#region-activity-panel`), `#developing-view` (`#learning-memory-panel`), multi-provider settings & per-user isolation in `monitor/`. |
| **P2 Testing & Release** | #41–#48 Unit/integration, Playwright UI checks, durability & runbook | Verified | `pytest`, Playwright `camera-network-boundary.spec.js`, UI ID contract check, `ruff`, `mypy`, and this runbook. |
