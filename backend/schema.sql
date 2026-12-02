-- p8-dashboard schema.
--
-- Applied automatically at every startup by app/db/postgres.py (the file is
-- read from disk, so this is the single source of truth). It is idempotent:
-- every statement is CREATE ... IF NOT EXISTS and changes stay additive, since
-- there is no migration tool. To create the database from scratch by hand:
--
--   createdb p8dashboard
--   psql -d p8dashboard -f backend/schema.sql

CREATE TABLE IF NOT EXISTS roles (
    name        TEXT PRIMARY KEY,
    description TEXT,
    permissions TEXT[] NOT NULL DEFAULT '{}',
    is_system   BOOLEAN NOT NULL DEFAULT FALSE,
    created_by  TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at  TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS users (
    id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    email         TEXT NOT NULL UNIQUE,
    full_name     TEXT NOT NULL DEFAULT '',
    password_hash TEXT NOT NULL,
    role          TEXT NOT NULL REFERENCES roles (name),
    is_active     BOOLEAN NOT NULL DEFAULT TRUE,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at    TIMESTAMPTZ,
    last_login_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS users_role_idx ON users (role);

-- At most one profile per user; it goes away with the user. Free-text details
-- the dashboard shows next to a person's name — never anything the
-- authorization layer reads.
CREATE TABLE IF NOT EXISTS profiles (
    user_id     UUID PRIMARY KEY REFERENCES users (id) ON DELETE CASCADE,
    affiliation TEXT NOT NULL DEFAULT '',
    job_title   TEXT NOT NULL DEFAULT '',
    about       TEXT NOT NULL DEFAULT '',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
