#!/usr/bin/env python
"""Publish a run's exported model to the Hub and point the Web App at it.

Reads the token from the environment (HF_TOKEN) or from the credential
file written by `huggingface-cli login`. The token is never printed, never
written to a file, and never passed on a command line.

    $env:HF_TOKEN = "<token>"
    python scripts/deploy_release.py --run chr22-3mer-v2

Add --no-azure to publish only, or --dry-run to see what would happen.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _az(args):
    r = subprocess.run(["az", *args], capture_output=True, text=True,
                       shell=(os.name == "nt"))
    return r.stdout if r.returncode == 0 else None


def _find_subscription(resource_group: str, app_name: str):
    """Which subscription actually holds the app.

    The CLI's default subscription is not necessarily the one with the app --
    this account has two both named "Azure for Students", and setting app
    settings against the wrong one fails with AuthorizationFailed, which reads
    like a permissions problem rather than a wrong-subscription problem.
    """
    out = _az(["account", "list", "--query", "[].id", "-o", "json"])
    if not out:
        return None
    for sub in json.loads(out):
        if _az(["webapp", "show", "--subscription", sub,
                "--resource-group", resource_group, "--name", app_name,
                "--query", "name", "-o", "tsv"]):
            return sub
    return None


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run name, e.g. chr22-3mer-v2")
    p.add_argument("--repo-id", default="Bharathikannan/logo")
    p.add_argument("--resource-group", default="mlprojectdocker")
    p.add_argument("--app-name", default="noncoding-genome-llm")
    p.add_argument("--subscription", default=None,
                   help="Azure subscription id. Default: whichever one actually "
                        "holds the app, found by searching, not the CLI default.")
    p.add_argument("--no-azure", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    build = ROOT / "build" / "hf" / a.run
    if not (build / "classifier.safetensors").is_file():
        print(f"no export at {build} -- run Part 10.3 first", file=sys.stderr)
        return 2

    files = sorted(f.name for f in build.iterdir() if f.is_file())
    print(f"run      : {a.run}")
    print(f"repo     : {a.repo_id}")
    print(f"files    : {', '.join(files)}")

    meta = json.loads((build / "classifier_config.json").read_text(encoding="utf-8"))
    val = meta.get("validation", {})
    print(f"window   : {meta['config']['sequence_bp']} bp | dataset {meta.get('dataset')}")
    print(f"val      : F1 {val.get('f1', float('nan')):.4f}  "
          f"AUROC {val.get('auroc', float('nan')):.4f}  "
          f"MCC {val.get('mcc', float('nan')):.4f}  (n={val.get('n')})")

    from huggingface_hub import HfApi
    api = HfApi()
    who = api.whoami()          # raises if there is no usable token
    print(f"hub user : {who.get('name')}")

    if a.dry_run:
        print("\n--dry-run: nothing uploaded, nothing deployed.")
        return 0

    commit = api.upload_folder(
        repo_id=a.repo_id, folder_path=str(build), repo_type="model",
        commit_message=f"{a.run}: promoter classifier "
                       f"({meta['config']['sequence_bp']} bp, "
                       f"val F1 {val.get('f1', 0):.4f})",
    )
    sha = getattr(commit, "oid", "") or ""
    print(f"\npublished: https://huggingface.co/{a.repo_id}/tree/{sha[:7]}")
    print(f"revision : {sha}")

    if a.no_azure:
        print("\n--no-azure: the Web App still serves the previous revision.")
        return 0

    sub = a.subscription or _find_subscription(a.resource_group, a.app_name)
    if sub is None:
        print(f"could not find {a.app_name} in any subscription you can see; "
              f"the model IS published at {sha[:7]}", file=sys.stderr)
        return 1

    settings = [
        f"HF_REPO_ID={a.repo_id}",
        "HF_CLASSIFIER_FILENAME=classifier.safetensors",
        "HF_CONFIG_FILENAME=classifier_config.json",
        f"HF_REVISION={sha}",
        "SKIP_MODEL_LOAD=false",
    ]
    cmd = ["az", "webapp", "config", "appsettings", "set",
           "--subscription", sub,
           "--resource-group", a.resource_group, "--name", a.app_name,
           "--settings", *settings, "-o", "none"]
    print("\naz webapp config appsettings set ...")
    r = subprocess.run(cmd, shell=(os.name == "nt"))
    if r.returncode != 0:
        print("azure update FAILED -- the model is published but not served",
              file=sys.stderr)
        return 1
    print("Web App updated. It restarts; give it a minute, then:")
    print(f"  curl https://{a.app_name}.azurewebsites.net/api/predict/status")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
