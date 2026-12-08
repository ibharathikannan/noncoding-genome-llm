"""Download and verify Priority 1 external datasets (Enhancer 2019 & DNA Methylation 2023).

Sources:
1. Enhancer (`iEnhancer-2L` benchmark — Liu et al., Bioinformatics 2016, 32(3):362-369;
   independent test set in Liu et al., Bioinformatics 2018, 34(22):3835-3842; also evaluated
   by Tan, Le, Yeh & Chua, Cells 2019, 8(7):767):
   - Sequences: lftxd1/iEnhancer-DLRA/datasets/{strong,weak,non}_{train,test}.txt
   - Cross-checked (100% sequence-set match on the 1,484 positive enhancers) against
     tkokkeng/DeployEnhancerModel/data/enhancer.csv (Tan et al. 2019 repo).
2. DNA Methylation (Zheng et al., Chemom. Intell. Lab. Syst. 2023 — MaskDNA-PGD / iDNA-MS):
   - Direct from willyzzz/MaskDNA-PGD/data/DNA_MS/tsv/{5hmC/5hmC_H.sapiens, 6mA/6mA_H.sapiens, 4mC/4mC_S.cerevisiae}/{train,test}.tsv

Outputs standardised CSVs (columns: sequence,label) under research/data/external/<task>/{train,test}.csv.
"""

from __future__ import annotations

import csv
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "external"

ENHANCER_BASE = "https://raw.githubusercontent.com/lftxd1/iEnhancer-DLRA/master/datasets"
TAN_ENHANCER_CSV = "https://raw.githubusercontent.com/tkokkeng/DeployEnhancerModel/master/data/enhancer.csv"
MASKDNA_BASE = "https://raw.githubusercontent.com/willyzzz/MaskDNA-PGD/main/data/DNA_MS/tsv"

METHYLATION_TASKS = {
    "methyl_5hmC_Hsapiens": "5hmC/5hmC_H.sapiens",
    "methyl_6mA_Hsapiens": "6mA/6mA_H.sapiens",
    "methyl_4mC_Scerevisiae": "4mC/4mC_S.cerevisiae",
}


def fetch_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "p8-research-fetch"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8")


def parse_lines(text: str) -> list[str]:
    seqs = []
    for line in text.splitlines():
        s = line.strip().upper()
        if not s or s.startswith(">"):
            continue
        seqs.append(s)
    return seqs


def write_split(path: Path, rows: list[tuple[str, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sequence", "label"])
        for seq, label in rows:
            w.writerow([seq, label])


def summarize_task(name: str, train: list[tuple[str, int]], test: list[tuple[str, int]]) -> dict:
    train_seqs = [s for s, _ in train]
    test_seqs = [s for s, _ in test]
    train_lens = sorted(set(len(s) for s in train_seqs))
    test_lens = sorted(set(len(s) for s in test_seqs))
    alphabet = sorted(set("".join(train_seqs + test_seqs)))
    overlap = len(set(train_seqs) & set(test_seqs))
    info = {
        "task": name,
        "train_n": len(train),
        "train_pos": sum(y for _, y in train),
        "train_neg": sum(1 - y for _, y in train),
        "test_n": len(test),
        "test_pos": sum(y for _, y in test),
        "test_neg": sum(1 - y for _, y in test),
        "train_lengths": train_lens,
        "test_lengths": test_lens,
        "alphabet": "".join(alphabet),
        "train_test_exact_overlap": overlap,
    }
    print(
        f"[{name}] train={info['train_n']} ({info['train_pos']}+/{info['train_neg']}-), "
        f"test={info['test_n']} ({info['test_pos']}+/{info['test_neg']}-), "
        f"len={train_lens}/{test_lens}, alpha={info['alphabet']}, overlap={overlap}"
    )
    return info


def fetch_enhancer() -> list[dict]:
    strong_tr = parse_lines(fetch_text(f"{ENHANCER_BASE}/strong_train.txt"))
    weak_tr = parse_lines(fetch_text(f"{ENHANCER_BASE}/weak_train.txt"))
    non_tr = parse_lines(fetch_text(f"{ENHANCER_BASE}/non_train.txt"))

    strong_te = parse_lines(fetch_text(f"{ENHANCER_BASE}/strong_test.txt"))
    weak_te = parse_lines(fetch_text(f"{ENHANCER_BASE}/weak_test.txt"))
    non_te = parse_lines(fetch_text(f"{ENHANCER_BASE}/non_test.txt"))

    # Cross-check against Tan et al. (2019) official DeployEnhancerModel/data/enhancer.csv
    tan_csv = fetch_text(TAN_ENHANCER_CSV)
    tan_seqs = [row["sequence"].strip().upper() for row in csv.DictReader(tan_csv.splitlines())]
    pos_tr_set = set(strong_tr + weak_tr)
    tan_set = set(tan_seqs)
    match_count = len(pos_tr_set & tan_set)
    print(
        f"[VERIFICATION] Enhancer train positives vs Tan et al. (2019) enhancer.csv: "
        f"{match_count}/{len(tan_set)} exact sequence matches "
        f"(extra in DLRA={len(pos_tr_set - tan_set)}, extra in Tan={len(tan_set - pos_tr_set)})"
    )
    assert match_count == len(tan_set) == 1484, "Mismatch against Tan et al. (2019) enhancer.csv!"

    # Layer 1: Enhancer (strong + weak) vs Non-enhancer
    l1_train = [(s, 1) for s in strong_tr + weak_tr] + [(s, 0) for s in non_tr]
    l1_test = [(s, 1) for s in strong_te + weak_te] + [(s, 0) for s in non_te]
    write_split(OUT_DIR / "enhancer_layer1" / "train.csv", l1_train)
    write_split(OUT_DIR / "enhancer_layer1" / "test.csv", l1_test)

    # Layer 2: Strong vs Weak enhancer
    l2_train = [(s, 1) for s in strong_tr] + [(s, 0) for s in weak_tr]
    l2_test = [(s, 1) for s in strong_te] + [(s, 0) for s in weak_te]
    write_split(OUT_DIR / "enhancer_layer2" / "train.csv", l2_train)
    write_split(OUT_DIR / "enhancer_layer2" / "test.csv", l2_test)

    return [
        summarize_task("enhancer_layer1", l1_train, l1_test),
        summarize_task("enhancer_layer2", l2_train, l2_test),
    ]


def parse_maskdna_tsv(text: str) -> list[tuple[str, int]]:
    rows = []
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        parts = line.strip().split("\t")
        if i == 0 and parts[0].lower() in {"index", "id", "label", "text", "sequence"}:
            # Header row: check column order
            continue
        # MaskDNA-PGD DNA_MS tsv format: inspect dynamically
        if len(parts) == 2:
            a, b = parts
            if a in {"0", "1"}:
                rows.append((b.strip().upper(), int(a)))
            elif b in {"0", "1"}:
                rows.append((a.strip().upper(), int(b)))
            else:
                raise ValueError(f"Unrecognized 2-col TSV row: {parts}")
        elif len(parts) >= 3:
            # Common format: index \t label \t text  OR  index \t text \t label
            if parts[1] in {"0", "1"}:
                rows.append((parts[2].strip().upper(), int(parts[1])))
            elif parts[2] in {"0", "1"}:
                rows.append((parts[1].strip().upper(), int(parts[2])))
            else:
                raise ValueError(f"Unrecognized 3-col TSV row: {parts}")
        else:
            raise ValueError(f"Unexpected TSV row: {line!r}")
    return rows


def fetch_methylation() -> list[dict]:
    summaries = []
    for task_name, subpath in METHYLATION_TASKS.items():
        tr_text = fetch_text(f"{MASKDNA_BASE}/{subpath}/train.tsv")
        te_text = fetch_text(f"{MASKDNA_BASE}/{subpath}/test.tsv")
        tr_rows = parse_maskdna_tsv(tr_text)
        te_rows = parse_maskdna_tsv(te_text)
        write_split(OUT_DIR / task_name / "train.csv", tr_rows)
        write_split(OUT_DIR / task_name / "test.csv", te_rows)
        summaries.append(summarize_task(task_name, tr_rows, te_rows))
    return summaries


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = fetch_enhancer() + fetch_methylation()
    (OUT_DIR / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved {len(meta)} external datasets to {OUT_DIR}")


if __name__ == "__main__":
    main()
