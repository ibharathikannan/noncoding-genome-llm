"""Assemble the P8 submission folder from the repository.

Everything here is a copy of something tracked in git, so the folder is
disposable: delete it and run this again. It is gitignored for that reason -
a zip of the repository does not belong inside the repository.

The code zip is produced with `git archive`, not by walking the working tree.
That is deliberate. `git archive` can only ever include tracked files, so the
untracked secrets in the working tree (backend/.env, .env.azure-admin,
.env.azuredb, frontend/.env.local) cannot leak into a submitted artefact even
by accident. A recursive copy with an exclude list would be one forgotten
pattern away from shipping a database password.

    python research/scripts/assemble_submission.py [--out DIR]
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DOCS = REPO / "research" / "docs"

# (source, destination folder, destination name or None to keep the source name)
ITEMS: list[tuple[Path, str, str | None]] = [
    # 1 - one journal report (double-column layout)
    (DOCS / "P8_Research_Report.docx", "1_Journal_Report",
     "P8_Research_Report.docx"),

    # 2 - the examiner presentation
    (DOCS / "P8_EXAMINER_PRESENTATION.pptx", "2_Presentation", None),
]



def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args],
                          check=True, capture_output=True, text=True).stdout


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "submission"))
    args = ap.parse_args()
    out = Path(args.out)

    dirty = git("status", "--porcelain").strip()
    if dirty:
        print("note: working tree is not clean; the zip packages HEAD, not your edits:")
        for line in dirty.splitlines():
            print("   ", line)
        print()

    if out.exists():
        shutil.rmtree(out)

    copied = 0
    missing = []
    for src, folder, rename in ITEMS:
        if not src.exists():
            missing.append(src.relative_to(REPO).as_posix())
            continue
        target_dir = out / folder
        target_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target_dir / (rename or src.name))
        copied += 1

    # The code is delivered as the public repository, not as an archive, so
    # the reviewer always gets the current tree rather than a snapshot that
    # goes stale the moment anything is committed.
    commit = git("rev-parse", "--short", "HEAD").strip()

    (out / "README.md").write_text(index_text(commit), encoding="utf-8")

    total = sum(1 for p in out.rglob("*") if p.is_file())
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"submission assembled at {out}")
    print(f"  documents copied : {copied}")
    print(f"  code              : repository at {commit} (no archive)")
    print(f"  total            : {total} files, {size / 1_048_576:.1f} MB")
    if missing:
        print("  MISSING          :", ", ".join(missing))
    return 0


def index_text(commit: str) -> str:
    return f"""# P8 Submission

**Project:** Interpretation of the non-coding genome using deep learning and a large language model
**Programme:** MTech (Artificial Intelligence Systems), Institute of Systems Science, National University of Singapore
**Source commit:** `{commit}`

| Folder | Deliverable | File |
| :--- | :--- | :--- |
| `1_Journal_Report` | Journal report (double-column) | `P8_Research_Report.docx` |
| `2_Presentation` | Examiner presentation (16 slides + speaker notes) | `P8_EXAMINER_PRESENTATION.pptx` |

## Quick Verification

```
pip install -r research/requirements.txt
python -m pytest research/tests -q                      # 80 tests
python research/scripts/fetch_external_datasets.py      # ~13s, integrity-checked
python research/scripts/audit_external_composition.py   # ~10s
```

End-to-end executed notebook: `research/notebooks/P8_NonCoding_Genome_Benchmark_Audit.ipynb`.
Live repository: https://github.com/ibharathikannan/noncoding-genome-llm
"""


if __name__ == "__main__":
    sys.exit(main())
