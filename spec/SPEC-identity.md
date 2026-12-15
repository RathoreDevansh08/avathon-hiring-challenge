# Spec: identity

Module id: `identity` · Package: `knowledge_assistant.identity` · Depends on: platform · Status: **Approved** (2026-12-15)

## Objective

Authenticate internal users with a username and password stored in Postgres (no SSO yet), and answer one question for the rest of the system: *which access-items can this user see?* The design must let an SSO/OIDC provider replace password login later without touching other modules.

## Requirements

### Data (schema `identity`)
- `teams(id, slug, name)`
- `users(id uuid, username unique citext, display_name, email unique, aliases text[], team_id, password_hash, is_active, failed_attempts, locked_until, created_at, last_login_at)`
- `access_items(id text pk, kind enum, name, team_id null)`. Kinds: `email_group, teams_channel, meeting, github_repo, sharepoint_folder, confluence_space`
- `user_access_items(user_id, access_item_id, granted_at)`. This represents the "common portal" mapping from the README.
- `auth_sessions(id, user_id, token_hash, created_at, expires_at, revoked_at)`
- `login_events(id, username_attempted, user_id null, success, reason, created_at)`

### Behavior
- Passwords are hashed with argon2id (`argon2-cffi` defaults). A minimum length of 12 is enforced when users are created.
- Login: `authenticate(username, password) -> AuthSession` raises `InvalidCredentials` with a generic message for both an unknown user and a wrong password. Timing is equalized with a dummy hash for unknown users.
- Lockout: 5 consecutive failures lock the account for 15 min. A success resets the counter.
- Sessions: a random 32-byte token goes to the client (Streamlit session state). Only its SHA-256 is stored. TTL is 8 h with sliding renewal on activity. `logout` revokes.
- `AccessContext`: an immutable value object `{user_id, username, team_ids: frozenset, access_item_ids: frozenset}` that is passed explicitly to retrieval/sessions. Every ACL decision is based on it.
- ACL rule (used by retrieval): a doc is visible iff `doc.access_item_ids ∩ ctx.access_item_ids ≠ ∅`, or the doc is a session upload owned by the user.
- `AuthProvider` protocol (`PasswordAuthProvider` now, OIDC later).
- Seed CLI: `identity seed --from data/seed` upserts teams, users, access items and mappings. Passwords come from `SEED_USER_PASSWORD` in env.

### Public API
`authenticate`, `resolve_session(token) -> AccessContext`, `logout(token)`, `get_access_context(user_id)`, `list_users()` (directory with display names, emails and aliases; ingestion's people registry is seeded from it, see [DATA-MODEL §4](DATA-MODEL.md#4-extracted-metadata-llm-per-document)), `AuthProvider`, `AccessContext` (also carries `person_id` = `person:<username>` so "me / my" in queries resolves), exceptions.

## Success Criteria

- [ ] No plaintext password or raw token appears in the DB or logs (test greps captured logs + table contents).
- [ ] The wrong-password and unknown-user responses are indistinguishable (message, and timing within 20%).
- [ ] The 6th attempt after 5 failures is rejected even with the correct password until the lock expires (fake clock).
- [ ] An expired or revoked token raises `SessionExpired`.
- [ ] `get_access_context` for every seed user matches `user_access.yaml` exactly.

## Boundaries (module-specific)

- Never: roll our own crypto. Never return a password hash from a public API. Never put ACL logic outside `AccessContext` + retrieval queries.
- Ask first: adding self-registration or password reset (out of scope for now).
