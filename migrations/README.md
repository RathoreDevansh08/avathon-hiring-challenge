# Migrations

One linear Alembic history for the whole app. Every revision touches exactly **one module's schema** (see `spec/SPEC.md` → Postgres ownership).

## Naming

`NNNN_<module>_<change>.py`, with a sequential 4-digit revision id:

```bash
uv run alembic revision --rev-id 0002 -m "identity: create users and access items"
# -> migrations/versions/0002_identity_create_users_and_access_items.py
```

## Rules

- Hand-write `upgrade()` **and** `downgrade()`. There is no autogenerate.
- Never edit a migration after it is merged. Add a new one instead.
- Commit the migration in the same commit as the code that needs it.
- Use `IF [NOT] EXISTS` where the operation allows it.

## Commands

```bash
uv run alembic upgrade head      # apply
uv run alembic downgrade -1      # step back one revision
uv run alembic current           # show applied revision
```
