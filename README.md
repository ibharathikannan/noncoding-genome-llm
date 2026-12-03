# p8-dashboard

A FastAPI + Next.js dashboard for **P8** — a PyTorch re-implementation of LOGO
(Yang et al. 2022, *Nucleic Acids Research* 50(14):e81) at reduced scale on a
single 8 GB RTX 5060.

It does two things:

1. **Monitors the training project.** It reads the run files that
   `p8-logo-pytorch` writes — `history.json`, `scaling_decisions.json`,
   `model_config.json` — and renders the pretraining curves, the documented
   scaling decisions, the paper's published baselines, the local-context MLM
   ceiling, and a pretrained-vs-random-init comparison.
2. **Is a full-stack app in its own right.** Registration, login, an httpOnly
   JWT session, users with create/edit/deactivate, roles with a permission
   catalogue, and account and profile pages.

Nothing from the PyTorch project is copied into this repository, and this
backend never imports from it or loads a model checkpoint. It reads JSON from a
directory you point it at.

---

## Architecture

```
browser ──▶ Next.js (port 3000) ──/api/*──▶ FastAPI (port 8000) ──▶ PostgreSQL
                   │                              │
            React pages, charts              reads P8_RUNS_DIR
                                             (run JSON, read-only)
```

The browser only ever talks to the Next.js origin. `/api/*` is rewritten
server-side to FastAPI (`frontend/next.config.ts`), so the session cookie is
same-origin, `httpOnly`, and **there is no CORS to configure**. The rewrite
target is baked in at build time from `BACKEND_URL`, which is why the Dockerfile
sets it as an `ENV` in the build stage.

```
backend/
  schema.sql              the database, applied at every startup (idempotent)
  app/main.py             app factory, lifespan, health check, router wiring
  app/core/               config (pydantic-settings), security (JWT + bcrypt),
                          permissions (the authorization catalogue)
  app/db/postgres.py      asyncpg pool, schema application, SQL helpers
  app/api/deps.py         dependency injection, Principal, require_permissions
  app/api/routers/        auth, users, roles, profile, p8
  app/repositories/       raw SQL, one module per table
  app/services/           business rules (users, p8) and domain errors
  app/p8/runs.py          the run-directory reader, with a small file cache
  app/p8/reference.py     the paper's published numbers, as constants
frontend/
  src/proxy.ts            anonymous visitors are bounced to /login (a UX gate)
  src/app/(dashboard)/    every signed-in page
  src/components/charts/  the SVG chart kit (no chart library)
  src/lib/                api client, auth context, formatting, nav
  src/services/           one module per backend router; pages never call api()
```

### Where the numbers come from

| Page | Source |
|---|---|
| Runs, run detail | `$P8_RUNS_DIR/<run>/history.json`, `model_config.json`, `scaling_decisions.json` |
| Scaling decisions | `$P8_RUNS_DIR/<run>/scaling_decisions.json` |
| Reference results | `backend/app/p8/reference.py` (constants) |
| Local-context ceiling | `backend/app/p8/reference.py`, plus the best run's own eval accuracy |
| Pretrained vs random | any `*.json` with a `results` object in the run directory |
| Promoter prediction | the classifier pulled from Hugging Face at start-up (`HF_REPO_ID`) |

`reference.py` holds the same figures as `REFERENCE_RESULTS` in the training
project's `src/logo/evaluate.py`. They are duplicated deliberately, so **if they
change there, change them here in the same commit.**

### The model the dashboard serves

The prediction page scores sequences with a promoter classifier fine-tuned from
this project's pretrained encoder. It follows the pattern the NeuroLens backend
already uses in production: the weights live on Hugging Face, the backend
downloads them once at start-up on a background thread, and the API answers
immediately while that happens. No weights are baked into the image.

The architecture is **not** copied into the backend. The Dockerfile copies
`research/src/logo` into the image and the backend imports it, so the model
that is served can never drift from the one that was trained. Locally the
backend finds the same package through `MODEL_CODE_DIR`.

`GET /api/model` reports the loader's state — `ready`, `loading`, `disabled` or
`error` — and the prediction page shows it. Set `SKIP_MODEL_LOAD=true` to run
the research pages with no model at all.

### What the research numbers actually say

The cross-validated comparison on chromosome 22 promoters (745 positives, 745
background windows, 10 folds) gives **pretrained F1 0.8423 ± 0.0237** against
**random-init 0.8326 ± 0.0212** — a gain of **+0.0097**, which is *smaller than
the spread between folds*. The dashboard says so in those words rather than
calling it a pass.

That is worth stating plainly because an earlier run of the same comparison
showed +0.102, and that number was an artifact: the random-init control
collapsed to predicting one class in three of five folds because the learning
rate was too low for training from scratch. Giving the control a fair budget
removed almost all of the apparent benefit. If you re-run this, check the
per-fold output of the baseline before believing any gain.

---

## Running it locally (two processes)

You need Python 3.12+, Node 22+, and a PostgreSQL you can reach.

### 1. PostgreSQL

Any instance will do. With Docker:

```powershell
docker run -d --name p8-dash-pg -e POSTGRES_PASSWORD=devpassword -e POSTGRES_DB=p8dashboard -p 5432:5432 postgres:16-alpine
```

The schema is applied automatically on backend startup. To create it by hand
instead:

```powershell
psql -d p8dashboard -f backend/schema.sql
```

### 2. Backend

```powershell
cd backend
python -m venv .venv
```

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

```powershell
Copy-Item .env.example .env
```

Then edit `backend/.env`: set `POSTGRES_PASSWORD`, generate a real
`JWT_SECRET_KEY`, and leave `P8_RUNS_DIR` blank unless the training
runs live somewhere other than `research/runs` in this repository, which is the
default.

```powershell
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

```powershell
.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

On first start it creates the `admin`, `user` and `researcher` roles and, if the
users table is empty, the administrator from `FIRST_ADMIN_EMAIL` /
`FIRST_ADMIN_PASSWORD`. Interactive API docs are at
<http://localhost:8000/docs> in development.

### 3. Frontend

In a second terminal:

```powershell
cd frontend
```

```powershell
npm install
```

```powershell
Copy-Item .env.example .env.local
```

```powershell
npm run dev
```

Open <http://localhost:3000> and sign in as the first administrator. Change that
password straight away on the account page.

---

## Running it as one container

The image runs both processes: uvicorn on `127.0.0.1:8000` (not published) and
the Next.js standalone server on `3000`. `start.sh` waits on both and exits if
either dies, so the platform restarts the container.

```powershell
docker build -t p8-dashboard:local .
```

The training runs are **not** baked into the image. Mount them read-only and
point `P8_RUNS_DIR` at the mount:

```powershell
docker run --rm -p 3000:3000 --env-file backend/.env -e POSTGRES_HOST=host.docker.internal -e P8_RUNS_DIR=/app/runs -v ${PWD}\research\runs:/app/runs:ro p8-dashboard:local
```

Without the mount the app still runs; the research pages show their empty state
and the backend logs one warning at boot. `backend/.env` is never copied into
the image (`.dockerignore` excludes `**/.env`) — configuration is passed in at
run time.

For deployment to Azure Container Registry and a Web App, see
[DEPLOY.md](DEPLOY.md).

---

## Authorization

A role is a named set of `resource:action` permissions, stored in Postgres. The
catalogue lives in `backend/app/core/permissions.py` and is the single source of
truth: add a permission there and it appears in the role editor automatically
(the frontend reads `GET /api/roles/permissions`).

| Role | Permissions |
|---|---|
| `admin` | always every permission in the catalogue, with no migration needed |
| `user` | none — can sign in and manage their own account and profile |
| `researcher` | `p8:read` — the research pages, and nothing administrative |

The user and their role are re-read from the database on **every** request, so
deactivating a user or editing a role takes effect immediately. Guard rails that
are enforced in `app/services/users.py` rather than the UI: you cannot change
your own role or deactivate yourself, only an admin can touch an admin or grant
the admin role, the last active administrator cannot be removed, and
self-registration always produces a plain `user`.

`frontend/src/proxy.ts` and `<RequirePermission>` are UX only — they keep people
out of pages that would just show errors. The API enforces permissions
regardless.

---

## Charts

Written by hand as inline SVG in `src/components/charts/`; there is no chart
library. Two forms cover every page: `LineChart` (multi-series, crosshair
readout, dashed reference annotations) and `GroupedBarChart` (horizontal,
zero-based, optional ± std whiskers).

The conventions they follow, which are worth keeping if you add a third:

- **One y-axis, always.** Loss and accuracy are two charts, never two scales on
  one plot.
- **Series colours are assigned by entity in a fixed order** from the
  `--color-series-*` tokens in `globals.css` — never cycled, never recoloured
  when a filter changes the series count. That order was validated for the dark
  surface (lightness band, chroma floor, adjacent colour-blind separation ≥ 8,
  normal-vision separation ≥ 15, ≥ 3:1 contrast).
- **A published reference value is not a series.** It is an annotation: a dashed
  violet rule with its own label, plus a sentence under the chart saying what it
  is and why it is not a like-for-like target.
- **Every chart has a table view** behind the toggle in its header, and a legend
  whenever there are two or more series, so identity is never colour alone.
- Axis labels carry units (`step`, `MLM accuracy`, `loss (nats)`, `AUROC`).

The scaling-decisions page has a print stylesheet: it is the documented record
the supervisor's written approval requires, so it drops the app chrome and
prints as ink on white.

---

## A note on pinned versions

The dependency versions here match the StockSense project deliberately, so this
app ships on a deployment path that is already proven. One consequence worth
knowing: **`next@16.3.5` has published advisories** (image-optimization RCE and
several cache-poisoning issues) that are fixed in `16.5.0`. `npm audit` reports
it as critical. The pin was kept for consistency with the reference stack rather
than silently bumped — upgrading is a one-line change in
`frontend/package.json`, and worth doing before this is exposed publicly.

---

## Testing what you changed

```powershell
cd frontend; npm run build
```

```powershell
cd frontend; npx eslint
```

The build runs TypeScript across every page, which catches the mistakes that
matter most here — a response shape in `src/lib/types.ts` drifting from the
pydantic schema it mirrors. ESLint also enforces that pages and components call
the backend through `src/services/*` rather than `api()` directly.
