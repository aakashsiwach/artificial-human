# Public access and user workspaces

Artificial Human's implementation and creator attribution are public. Only genuine private data is access-controlled.

## Public without an account

- Read-only runtime overview and neural telemetry.
- Project architecture, implementation and source references.
- Creator attribution: Aakash Siwach.

## Account workspaces

Visitors can create an account with a username and password (minimum 12 characters). Each registered account receives a signed, HTTP-only session cookie and an independent in-process ArtificialOrganism workspace. User chat requests and working-memory sessions are scoped to that workspace. Non-owner accounts cannot call owner memory, identity, learning-review or administrative endpoints.

Each user can configure an OpenAI-compatible HTTPS endpoint, model name and API key at /settings/provider. API keys are encrypted in SQLite using a key derived from ARTIFICIAL_HUMAN_ACCOUNT_ENCRYPTION_KEY (or the session secret as a fallback). The API never returns the stored key; the UI clears the input after saving.

## Deployment requirements and current limits

Set these Render environment variables:

- ARTIFICIAL_HUMAN_ACCOUNT_ENCRYPTION_KEY: stable, random secret of at least 32 characters. Do not rotate it without re-encrypting stored keys.
- ARTIFICIAL_HUMAN_ACCOUNT_DB_PATH: path to the account SQLite database.
- ARTIFICIAL_HUMAN_AUTH_SESSION_SECRET: stable session-signing secret.
- ARTIFICIAL_HUMAN_AUTH_USERNAME and ARTIFICIAL_HUMAN_AUTH_PASSWORD_HASH: creator's owner login.

**Important:** the default SQLite path is on the service filesystem. On hosts with ephemeral filesystems, account records and encrypted provider keys are lost on restart/redeploy. Mount persistent storage or use a managed database before treating registration as production-durable.

User chat and memory workspaces are currently in-process and volatile. They are isolated between users but reset on process restart; durable per-user conversation history and long-term memory are a follow-up storage migration. The creator's existing organism and private owner data remain separate.

This is an initial multi-user foundation, not a claim of production-grade scale, email verification, billing, quotas, or abuse protection beyond basic registration/login rate limiting.
