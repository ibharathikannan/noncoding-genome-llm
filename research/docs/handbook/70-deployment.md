# Part VI · From checkpoint to product

# 23. The deployable classifier

## 23.1 What gets shipped

Pretraining produces `checkpoint.pt` — the encoder plus the MLM head. That is
not a product. `scripts/train_classifier.py` fine-tunes a classification head
on the promoter task and saves a self-describing artifact:

| Key | Contents |
|---|---|
| `model_state_dict` | the weights |
| `config` | the full `LogoConfig` the weights were built from |
| `kmer`, `max_length` | tokenisation the model expects |
| `num_labels`, `labels` | `["not promoter", "promoter"]` |
| `task` | `promoter-chr22` |
| `trained_from` | the checkpoint path |
| `dataset` | the CSV it was fine-tuned on |
| `validation` | held-out metrics, all nine of them |
| `history` | per-epoch train loss, val F1, val AUROC |

The point of carrying the config inside the artifact is that inference never
has to guess. `LogoConfig(**meta["config"])` reconstructs exactly the
architecture the weights belong to; a mismatch becomes a load error rather than
silently wrong predictions.

The currently shipped classifier reports:

| metric | value |
|---|---:|
| Accuracy | 0.8490 |
| Precision | 0.8514 |
| Recall | 0.8456 |
| Specificity | 0.8523 |
| F1 | 0.8485 |
| MCC | 0.6980 |
| AUROC | 0.9290 |
| AUPRC | 0.9449 |
| n (held out) | 298 |

> !!These are **one split**, not cross-validated, and — more importantly — the
> deployed classifier was trained on `data/promoters_chr22.csv`, the superseded
> 300 bp random-negative dataset where GC content alone scores 0.7993. The
> number is honest for what it is and a poor guide to what the model
> understands. The predict page in the dashboard says so, on the page, beside
> the prediction.

## 23.2 Hugging Face export

`scripts/export_for_hf.py` packages the artifact into the layout the Hub
expects: `config.json`, `classifier_config.json`, `tokenizer.json`,
`training.json` and a generated `README.md` model card carrying the validation
table and the caveats above.

**The upload itself is deliberately not automated.** It publishes publicly and
requires a personal access token; both of those are the user's decision and the
user's credential, not something a build script should hold.

## 23.3 Inference

`backend/app/ml/model_service.py` loads the classifier once, on a background
thread, behind a lock:

- The API answers immediately; `/api/model` reports `not loaded` → `loading` →
  `ready` or `error`, so the UI can show honest status rather than hanging.
- Hugging Face is the source of truth; a local checkpoint is the fallback,
  which is what local development and the tests use. A 404 from the Hub is
  logged as a warning and the local file is used — observed behaviour, not
  theory, since the Hub repository does not exist yet.
- `SKIP_MODEL_LOAD` disables it entirely for tests.

Inference is **CPU-only, deliberately**. The model is about 4 MB and scoring one
window is milliseconds, so a GPU would buy nothing and would tie the web tier to
a GPU SKU.

Two details in `predict()` are worth copying:

```python
# Encoded exactly as SequenceClassificationDataset does at training time:
# frame 0, special tokens, padded to max_length. Anything else here and the
# model would see a different input shape than it was trained on.
```

and the windowing:

```python
# The model was trained on a fixed window. A longer sequence is scored in
# consecutive windows so the caller sees where the signal is, rather than
# the model silently reading only the first 300 bases.
```

Silently truncating input is the kind of thing that produces a plausible wrong
answer — the fifth trap of chapter 22 in a different costume.

## 23.4 The architecture is not duplicated

The backend imports `logo` — the training project's own package — from
`research/src` locally, and from `/app/logo` in the container, where the
Dockerfile copies it. One definition of the model, no drift between what was
trained and what is served.

This is worth insisting on. The usual failure is a hand-written "inference
model" that is subtly not the training model, and the symptom is predictions
that are wrong in ways nobody can reproduce in the notebook.

---

# 24. The dashboard

## 24.1 Why it exists

A supervisor asks "what did you find?" and "how do I know?". A folder of JSON
files is not an answer. The dashboard reads the training project's own run
files directly — nothing is copied, retyped or transcribed — and renders them
with the caveats attached.

The design rule throughout: **the page must not overstate.** Concretely, the
comparison page computes the fold-to-fold spread and refuses to call a gain a
win when the gain is smaller than it, with the reasoning printed on the page.

## 24.2 Pages

| Page | What it shows |
|---|---|
| Overview | run inventory and status |
| Runs | per-run config, history, artifacts |
| Scaling decisions | the table from §10.4, printable |
| Promoter prediction | live inference, with the caveats beside the result |
| Reference results | the paper's own tables, for comparison |
| Local-context ceiling | the MLM ceiling analysis of §16.4 |
| Pretrained vs random | the benchmark, the verdict, the config block |
| Users / Roles / Profile | RBAC administration |

## 24.3 Stack

| Layer | Choice |
|---|---|
| API | FastAPI, app-factory pattern, asyncpg |
| Auth | PyJWT HS256 in an httpOnly same-origin cookie, bcrypt hashing |
| Authorisation | `require_permissions()` dependency; roles carry permission lists |
| Frontend | Next.js App Router, Tailwind v4, `output: "standalone"` |
| Charts | hand-rolled SVG against a validated palette |
| Container | one image, Next.js on 3000, uvicorn on 127.0.0.1:8000 |

## 24.4 Reading run files safely

`backend/app/p8/runs.py` is small but every function in it is defensive, because
it reads files a human may have edited:

- `is_safe_run_name()` rejects anything that could traverse out of the runs
  directory.
- `read_json()` caches by mtime so a page refresh does not re-parse megabytes.
- `comparison_files()` lists only JSON that actually *has* the right shape —
  a `results` dict — so the picker never offers a file that would render blank.

That last one was a real fix. The run directory also collects benchmark output
and analyses; offering those in the comparison picker presented a choice that
rendered nothing when taken.

## 24.5 A charting rule worth stating

The comparison chart draws **two** series — pretrained and random init — even
though the file now carries five arms. That is not an oversight.

Five categorical hues on one dark surface do not separate safely. Stepping in a
fifth slot put the orange/yellow pair at ΔE 9.8 for normal vision, below the 15
floor at which two readers can reliably tell them apart. The other three arms
are carried by the stat tiles and the data table, where identity is text rather
than hue and nothing needs to be distinguished by colour.

The general rule: when a palette cannot express the number of series you have,
**cut series or change the encoding** — do not generate another hue and hope.

---

# 25. Deployment

## 25.1 The pipeline

```
push to main ──▶ GitHub Actions ──▶ <registry>.azurecr.io/p8-dashboard:latest
                                             │
                                      ACR webhook (one-time)
                                             ▼
                                    Azure Web App restarts
```

Registry credentials live **only** as the `ACR_USERNAME` and `ACR_PASSWORD`
GitHub secrets that the workflow reads. They are never in a file in the
repository, never in `.env`, never in the image. A `.env.example` documents the
shape of the configuration without carrying any value.

## 25.2 What is and is not done

The workflow file, the Dockerfile and `start.sh` are written and committed.
**Nothing has been applied to Azure.** No image has been built or pushed from
here, no Azure resource created, no webhook configured. `DEPLOY.md` carries the
exact commands for the one-time steps, which are the user's to run and require
their own subscription.

This separation is intentional and worth imitating: a build pipeline can be
fully specified in a repository without any part of it having been executed
against live infrastructure by whoever wrote it.

## 25.3 The one setting that always catches people

```powershell
az webapp config appsettings set --resource-group <rg> --name <app> --settings WEBSITES_PORT=3000
```

The container publishes only 3000 (Next.js). uvicorn stays on `127.0.0.1:8000`
where nothing outside the container can reach it, and the frontend proxies to it
through build-time `rewrites()`. Without `WEBSITES_PORT`, Azure probes the wrong
port and the app appears to start and then die.
