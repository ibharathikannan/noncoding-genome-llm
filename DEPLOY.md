# Deploying

**This is deployed and live:** <https://noncoding-genome-llm.azurewebsites.net>

| | |
|---|---|
| Image | `mlprojectdocker.azurecr.io/noncoding-genome-llm:latest` |
| Web App | `noncoding-genome-llm`, resource group `mlprojectdocker`, Japan East |
| Subscription | `cc18b80c-7501-43cf-ab29-446b965b1dfa` ("Azure for Students") |
| App Service Plan | `ASP-bharathikannanapigroup-9cca` (B1), **shared with `neurolens-xai`** |
| Database | Neon Postgres, database `p8dashboard` on the project StockSense also uses |
| Model | not loaded -- `SKIP_MODEL_LOAD=true` until the classifier is on Hugging Face |

```
docker build ──▶ docker push ──▶ mlprojectdocker.azurecr.io/noncoding-genome-llm:latest
                                          │
                                   az webapp restart
                                          ▼
                                 Azure Web App pulls :latest
```

## Three things to know about this deployment

**There is no ACR webhook.** The registry is on the Basic SKU, which allows two
webhooks, and `neurolensxai` and `stocksenseg13` already hold both. Deployment
is therefore an explicit `az webapp restart` after a push, not automatic.
`DOCKER_ENABLE_CI=true` is already set, so if a slot is freed or the registry
moves to Standard, the webhook in step 4 is the only thing left to add.

**The App Service Plan is shared with NeuroLens.** B1 is one core and 1.75 GB
of RAM for both container apps. That is fine while this app runs with
`SKIP_MODEL_LOAD=true`; once the promoter classifier is loading as well, watch
for restarts under memory pressure and move this app to its own B1 if they
appear.

**The database is shared at the server level, not the schema level.** StockSense
uses `neondb` on the same Neon project and has its own `users`, `roles` and
`profiles` tables. This app uses a separate database, `p8dashboard`, created
for it. Do not point `POSTGRES_DB` at `neondb` -- the three table names collide
and `schema.sql` is applied at every startup.

## Deploying a change

```powershell
az acr login --name mlprojectdocker
```

```powershell
docker build -t mlprojectdocker.azurecr.io/noncoding-genome-llm:latest .
```

```powershell
docker push mlprojectdocker.azurecr.io/noncoding-genome-llm:latest
```

```powershell
az webapp restart -g mlprojectdocker -n noncoding-genome-llm --subscription cc18b80c-7501-43cf-ab29-446b965b1dfa
```

The first start after a push takes a minute or two: the platform pulls a 1.8 GB
image before the container runs.

## Turning the model on

Once the classifier is published to Hugging Face, no rebuild is needed:

```powershell
az webapp config appsettings set -g mlprojectdocker -n noncoding-genome-llm --subscription cc18b80c-7501-43cf-ab29-446b965b1dfa --settings SKIP_MODEL_LOAD=false
```

```powershell
az webapp restart -g mlprojectdocker -n noncoding-genome-llm --subscription cc18b80c-7501-43cf-ab29-446b965b1dfa
```

`GET /api/model` reports `loading`, then `ready`.

## Adding an account for a reviewer

`ALLOW_REGISTRATION=false` in production, so the sign-in page offers no sign-up
link and `POST /api/auth/register` answers 403. Create reviewer accounts from
**Administration -> Users -> New user**, with the `researcher` role: the
research pages, and nothing administrative.

---

## The original one-time setup, for reference

The steps below were used to create what is described above, and are kept so the
deployment can be rebuilt from nothing or repeated for another environment.

---

### One-time setup

#### 1. The two GitHub secrets

The workflow authenticates to ACR with `ACR_USERNAME` and `ACR_PASSWORD` and
nothing else. Get them from the registry's admin user:

```powershell
az acr credential show --name mlprojectdocker --query "{username:username,password:passwords[0].value}" -o tsv
```

Add them as **repository** secrets (Settings → Secrets and variables → Actions →
New repository secret), named exactly `ACR_USERNAME` and `ACR_PASSWORD`.

> Never put these in a file in the repository, in `.env`, or in the image. The
> workflow is the only thing that reads them.

#### 2. The Web App

> !!**The image name in the workflow must equal the image the Web App runs.**
> These drifted apart on the live deployment: `.github/workflows/cicd.yaml`
> built `p8-dashboard:latest` while the Web App was created against
> `noncoding-genome-llm:latest`. Nothing failed. CI stayed green, the push
> succeeded, and the running container simply never changed -- for long enough
> that it predated a field added to `LogoConfig`, and the model then failed to
> load with `unexpected keyword argument 'conv_kernel_sizes'`, which names the
> symptom and not the cause. Check the two agree:
>
> ```powershell
> az webapp config container show --resource-group <rg> --name <app> --query "[?name=='DOCKER_CUSTOM_IMAGE_NAME'].value" -o tsv
> ```

Create a Web App for Containers pointing at the image. Pick your own app name;
`p8-dashboard-g13` is used below.

```powershell
az webapp create --resource-group <your-resource-group> --plan <your-app-service-plan> --name p8-dashboard-g13 --deployment-container-image-name mlprojectdocker.azurecr.io/p8-dashboard:latest
```

```powershell
az webapp config appsettings set --resource-group <your-resource-group> --name p8-dashboard-g13 --settings WEBSITES_PORT=3000
```

`WEBSITES_PORT=3000` matters: the container publishes only 3000 (Next.js), and
uvicorn stays on `127.0.0.1:8000` where nothing outside the container can reach
it.

Let the Web App pull from ACR with its managed identity:

```powershell
az webapp config set --resource-group <your-resource-group> --name p8-dashboard-g13 --generic-configurations "{\"acrUseManagedIdentityCreds\": true}"
```

```powershell
az role assignment create --assignee $(az webapp identity assign --resource-group <your-resource-group> --name p8-dashboard-g13 --query principalId -o tsv) --role AcrPull --scope $(az acr show --name mlprojectdocker --query id -o tsv)
```

#### 3. Application settings

Every value in `backend/.env.example` is an app setting here. The ones that must
be set:

| Setting | Value |
|---|---|
| `WEBSITES_PORT` | `3000` |
| `ENVIRONMENT` | `production` — hides `/docs` and rejects the sample JWT secret |
| `POSTGRES_HOST` | your Azure Database for PostgreSQL host |
| `POSTGRES_DB` / `POSTGRES_USER` / `POSTGRES_PASSWORD` | your database |
| `POSTGRES_SSLMODE` | `require` — Azure PostgreSQL will not accept less |
| `JWT_SECRET_KEY` | a real secret, 32+ characters (see below) |
| `COOKIE_SECURE` | `true` — the app is served over HTTPS |
| `FIRST_ADMIN_EMAIL` / `FIRST_ADMIN_PASSWORD` | the bootstrap administrator |
| `ALLOW_REGISTRATION` | `false` in production, unless self-signup is wanted |
| `P8_RUNS_DIR` | `/app/runs` (see "Training runs" below) |
| `HF_REPO_ID` | the Hugging Face repository holding the classifier |
| `HF_REVISION` | a commit sha — pin it, so a redeploy cannot silently change the model |
| `HF_TOKEN` | only for a private repository; set it from Key Vault, never on a command line |
| `SKIP_MODEL_LOAD` | `true` to deploy the research pages without an inference model |

```powershell
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

```powershell
az webapp config appsettings set --resource-group <your-resource-group> --name p8-dashboard-g13 --settings ENVIRONMENT=production COOKIE_SECURE=true POSTGRES_SSLMODE=require P8_RUNS_DIR=/app/runs
```

Set the secrets interactively in the portal, or from Key Vault references — not
on a command line that lands in your shell history.

The schema is created on first startup, so there is no migration step. If you
would rather create it ahead of time, run `backend/schema.sql` against the
database yourself.

#### 4. The ACR webhook (continuous deployment)

This is what makes a push to `main` reach the running site. Create it once:

```powershell
az acr webhook create --registry mlprojectdocker --name p8dashboardg13 --uri $(az webapp deployment container config --resource-group <your-resource-group> --name p8-dashboard-g13 --enable-cd true --query CI_CD_URL -o tsv) --actions push --scope p8-dashboard:latest
```

The `--scope` is what keeps it from firing on every other image in the shared
registry. Check it fired with `az acr webhook list-events --registry
mlprojectdocker --name p8dashboardg13`.

#### 5. The inference model

The image contains **no model weights**. At start-up the backend downloads the
classifier named by `HF_REPO_ID` into `HF_HOME` (`/app/.cache/huggingface`) and
holds it in memory. The API answers immediately while that happens, so a slow
or unreachable Hugging Face delays predictions, never start-up.

Publish the model first — it is your account, your token, so this part is yours
to run:

```powershell
python research/scripts/export_for_hf.py --run research/runs/chr22-3mer-long
```

```powershell
hf auth login
```

```powershell
hf upload Bharathikannan/logo research/build/hf/chr22-3mer-long . --repo-type model
```

Then point the Web App at it, pinning the commit so a redeploy cannot quietly
pick up a different model:

```powershell
az webapp config appsettings set --resource-group <your-resource-group> --name p8-dashboard-g13 --settings HF_REPO_ID=Bharathikannan/logo SKIP_MODEL_LOAD=false HF_REVISION=<commit-sha>
```

Check it came up — `status` should be `ready` and `source` should name Hugging
Face rather than a local file:

```powershell
curl https://p8-dashboard-g13.azurewebsites.net/api/model
```

**Sizing.** Inference is CPU-only and the model is about 4 MB, so a 300 bp
window scores in roughly 10 ms. What it costs is memory: torch plus the loaded
model needs around 600 MB of resident memory, so the Web App needs a plan with
at least 1.75 GB (B1 is tight; B2 or P1v3 is comfortable). If the container is
killed on start-up, that is almost always memory, not the model.

To deploy without inference at all — the research pages only — set
`SKIP_MODEL_LOAD=true`. `/api/model` then reports `disabled` and the prediction
page says so rather than failing.

#### 6. Training runs in the container

The image deliberately does **not** contain `runs/` — checkpoints are ~11 MB
each and training artefacts have no business in a web image. `P8_RUNS_DIR`
defaults to `/app/runs`, which is an empty directory in the image: the research
pages render their empty state and the backend logs one warning at boot.

To serve real runs, mount a share at `/app/runs`:

```powershell
az webapp config storage-account add --resource-group <your-resource-group> --name p8-dashboard-g13 --custom-id p8runs --storage-type AzureFiles --account-name <storage-account> --share-name p8-runs --access-key <key> --mount-path /app/runs
```

Then upload the run directories (`history.json`, `scaling_decisions.json`,
`model_config.json`; `checkpoint.pt` is optional — only its file size is read)
to that file share. The reader picks up new files on the next request, with a
`P8_CACHE_SECONDS` delay; no restart.

If you would rather keep the dashboard local to the training machine, skip this
entirely and run the container as in the README, with a bind mount.

---

### Deploying

After the setup above, deployment is a push:

```powershell
git push origin main
```

GitHub Actions builds the image, pushes `p8-dashboard:latest`, and the webhook
restarts the Web App. Watch it:

```powershell
gh run watch
```

```powershell
az webapp log tail --resource-group <your-resource-group> --name p8-dashboard-g13
```

To build and push by hand (for a one-off, or to test the image before wiring up
Actions):

```powershell
az acr login --name mlprojectdocker
```

```powershell
docker build -t mlprojectdocker.azurecr.io/p8-dashboard:latest .
```

```powershell
docker push mlprojectdocker.azurecr.io/p8-dashboard:latest
```

---

### Checking a deployment

```powershell
curl https://p8-dashboard-g13.azurewebsites.net/api/health
```

`{"status":"ok"}` means the container is up **and** reached the database; a 503
means uvicorn is running but Postgres is not reachable — check
`POSTGRES_SSLMODE=require` and the database firewall rule allowing Azure
services.

Other things worth checking on a first deployment:

- The login page loads and signing in as `FIRST_ADMIN_EMAIL` works. If the
  cookie does not stick, `COOKIE_SECURE` is `true` and the site is HTTPS.
- `/docs` returns 404. If it does not, `ENVIRONMENT` is not `production`.
- The container boots at all. If the Web App restarts in a loop, read the log
  stream: a `JWT_SECRET_KEY` shorter than 32 characters, or still the sample
  value with `ENVIRONMENT=production`, makes the backend refuse to start — by
  design — and `start.sh` then exits the container.

---

### Rollback

Images are tagged `latest` only, so roll back by digest:

```powershell
az acr manifest list-metadata --name mlprojectdocker/p8-dashboard --orderby time_desc --query "[].{digest:digest,time:timestamp}" -o table
```

```powershell
az webapp config container set --resource-group <your-resource-group> --name p8-dashboard-g13 --container-image-name mlprojectdocker.azurecr.io/p8-dashboard@sha256:<digest>
```

Set it back to `:latest` afterwards, or the webhook will have nothing to update.
If you expect to roll back often, add a `${{ github.sha }}` tag alongside
`latest` in `.github/workflows/cicd.yaml` and deploy that instead.
