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
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DOCS = REPO / "research" / "docs"

# (source, destination folder, destination name or None to keep the source name)
ITEMS: list[tuple[Path, str, str | None]] = [
    # 1 - the journal report, in every layout built
    (DOCS / "P8_JOURNAL_REPORT_elsevier.docx", "1_Journal_Report",
     "P8_Journal_Report_Elsevier_2column.docx"),
    (DOCS / "P8_JOURNAL_REPORT.docx", "1_Journal_Report",
     "P8_Journal_Report_AIJR_1column.docx"),
    (DOCS / "P8_JOURNAL_REPORT_2col.docx", "1_Journal_Report",
     "P8_Journal_Report_AIJR_2column.docx"),
    (DOCS / "P8_JOURNAL_REPORT.md", "1_Journal_Report",
     "P8_Journal_Report_source.md"),

    # 2 - the examiner presentation
    (DOCS / "P8_EXAMINER_PRESENTATION.pptx", "2_Presentation", None),

    # 4 - supporting material
    (DOCS / "P8_PROJECT_EXPLAINED.docx", "4_Supporting_Documents", None),
    (DOCS / "P8_PROJECT_EXPLAINED.md", "4_Supporting_Documents", None),
    (DOCS / "FINAL_RESEARCH_SUMMARY.md", "4_Supporting_Documents", None),
    (DOCS / "LITERATURE_AND_CITATIONS_AUDIT.md", "4_Supporting_Documents", None),
    (REPO / "README.md", "4_Supporting_Documents", "Repository_README.md"),
]

VIDEO_NOTE = """Section 4 of the submission - video of system modelling and use case demo.

Place the recording, or a text file containing its link, in this folder.

The two-part plan is in the repository README under
"SECTION 4 : VIDEO OF SYSTEM MODELLING & USE CASE DEMO":

  Part A  demonstrates the dashboard - the documented scaling record, the
          pretraining curves against the published plateau, the local-context
          ceiling and the open discrepancy it exposes, the pretrained-versus
          -random comparison, and live scoring of a DNA sequence.

  Part B  explains how it works and what it found - the architecture and its
          fidelity check, the tokenisation ambiguity, why a 67-parameter
          regression was added as a control, what the k-mer-preserving shuffle
          does and why k=3 is the minimum order, the measurement errors that
          had to be fixed, and the limits of what can be claimed at this scale.
"""


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args],
                          check=True, capture_output=True, text=True).stdout


def build_code_zip(dest: Path) -> tuple[int, str]:
    """Package the tracked tree with `git archive`; return (file count, commit)."""
    commit = git("rev-parse", "--short", "HEAD").strip()
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "-C", str(REPO), "archive", "--format=zip", "-9",
         f"--prefix=noncoding-genome-llm-{commit}/", "-o", str(dest), "HEAD"],
        check=True,
    )
    with zipfile.ZipFile(dest) as z:
        names = z.namelist()
    return len(names), commit


def audit_zip(path: Path) -> list[str]:
    """Return anything in the zip that looks like it should not be shipped."""
    suspicious = []
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            base = Path(n).name
            if base.startswith(".env") and base != ".env.example":
                suspicious.append(n)
            if base.endswith((".pem", ".key", ".pfx", ".p12")):
                suspicious.append(n)
    return suspicious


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

    figures = DOCS / "figures"
    if figures.is_dir():
        shutil.copytree(figures, out / "4_Supporting_Documents" / "figures")

    (out / "5_Video").mkdir(parents=True, exist_ok=True)
    (out / "5_Video" / "PLACE_VIDEO_HERE.txt").write_text(VIDEO_NOTE, encoding="utf-8")

    zip_path = out / "3_Code" / "noncoding-genome-llm-source.zip"
    n_files, commit = build_code_zip(zip_path)

    leaks = audit_zip(zip_path)
    if leaks:
        print("REFUSING to finish: the code zip contains files that look like secrets:")
        for n in leaks:
            print("   ", n)
        return 1

    (out / "README.md").write_text(index_text(commit, n_files), encoding="utf-8")

    total = sum(1 for p in out.rglob("*") if p.is_file())
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"submission assembled at {out}")
    print(f"  documents copied : {copied}")
    print(f"  code zip         : {n_files} tracked files at {commit}, "
          f"{zip_path.stat().st_size / 1_048_576:.1f} MB")
    print(f"  secret audit     : clean")
    print(f"  total            : {total} files, {size / 1_048_576:.1f} MB")
    if missing:
        print("  MISSING          :", ", ".join(missing))
    return 0


def index_text(commit: str, n_files: int) -> str:
    return f"""# P8 Submission

**Project:** Interpretation of the non-coding genome using deep learning and a
large language model
**Programme:** MTech (Artificial Intelligence Systems), Institute of Systems
Science, National University of Singapore
**Source commit:** `{commit}`

| Folder | Deliverable | Contents |
| :--- | :--- | :--- |
| `1_Journal_Report` | One journal report | The report in three layouts, plus the markdown it is built from |
| `2_Presentation` | Presentation to examiners | 16 slides, speaker notes on every slide |
| `3_Code` | Zip file containing codes used | {n_files} tracked files at commit `{commit}` |
| `4_Supporting_Documents` | — | End-to-end explainer, research summary, citations audit, figures |
| `5_Video` | Video (optional) | Recording goes here |

## 1 — Journal report

Three layouts of the same content, built from one markdown source:

- `P8_Journal_Report_Elsevier_2column.docx` — the research-article layout of
  *Chemometrics and Intelligent Laboratory Systems*, 6 pages. This is the
  format to submit to a journal.
- `P8_Journal_Report_AIJR_1column.docx` — the AIJR template supplied with the
  course briefing, single column as that template specifies, 11 pages.
- `P8_Journal_Report_AIJR_2column.docx` — the same template at the briefing's
  "double column", 10 pages.

Rebuild any of them from `P8_Journal_Report_source.md`:

```
node research/scripts/build_journal_docx.js <in.md> <out.docx> 1    # AIJR, 1 column
node research/scripts/build_journal_docx.js <in.md> <out.docx> 2    # AIJR, 2 column
node research/scripts/build_journal_docx_elsevier.js <in.md> <out.docx>
```

## 2 — Presentation

`P8_EXAMINER_PRESENTATION.pptx`. Speaker notes carry the framing for each slide
and the answers to the questions most likely to be asked.

## 3 — Code

`noncoding-genome-llm-source.zip`, produced with `git archive` from commit
`{commit}`, so it contains tracked files only and no local configuration or
credentials.

To run it:

```
pip install -r research/requirements.txt
python -m pytest research/tests -q                      # 80 tests
python research/scripts/fetch_external_datasets.py      # ~13s, integrity-checked
python research/scripts/audit_external_composition.py   # ~10s
```

`research/notebooks/LOGO_P8_Control_Center.ipynb` runs the project end to end in
fourteen parts, with all outputs saved.

Live repository: https://github.com/ibharathikannan/noncoding-genome-llm

## 4 — Supporting documents

- `P8_PROJECT_EXPLAINED.docx` — the reasoning underneath the report, written to
  be defended from: background, method, each finding with the comparison that
  makes it mean something, the limitations, and a question bank.
- `FINAL_RESEARCH_SUMMARY.md` — every result with the run file that produced it.
- `LITERATURE_AND_CITATIONS_AUDIT.md` — each citation checked against its source.
- `figures/` — the three figures at full resolution.

## 5 — Video

Not yet recorded. See `PLACE_VIDEO_HERE.txt`.

---

*Rebuild this folder with `python research/scripts/assemble_submission.py`.*
"""


if __name__ == "__main__":
    sys.exit(main())
