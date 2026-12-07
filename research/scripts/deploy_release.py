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


def _package_changed_after_image(subscription, registry, repository):
    """Has research/src/logo changed since the deployed image was built?

    The architecture is not pulled from the Hub. The Dockerfile copies
    research/src/logo into the image, so the container rebuilds the model
    from *its* copy of the package while the weights come from Hugging Face.
    Publish a model whose config carries a field that copy predates and the
    load fails: the backend's drift tolerance drops the unknown field, and
    the state_dict then no longer matches what it built. conv_kernel_sizes
    did exactly this in production; head_type was the next such field.

    Returns (package_iso, image_iso) when the package is newer, else None.
    Any failure to establish either timestamp returns None -- this check
    refuses a deploy, so it must never refuse one on its own uncertainty.
    """
    out = _az(["acr", "repository", "show", "--subscription", subscription,
               "--name", registry, "--repository", repository,
               "--query", "lastUpdateTime", "-o", "tsv"])
    if not out or not out.strip():
        return None
    image = out.strip()

    r = subprocess.run(["git", "log", "-1", "--format=%cI", "--", "src/logo"],
                       capture_output=True, text=True, cwd=ROOT)
    if r.returncode != 0 or not r.stdout.strip():
        return None
    package = r.stdout.strip()

    try:
        return (package, image) if _as_utc(package) > _as_utc(image) else None
    except ValueError:
        return None


def _as_utc(value):
    """Parse an ISO timestamp, tolerating ACR's seven-digit fractional second.

    datetime.fromisoformat accepts three or six fractional digits; ACR emits
    seven ("11:19:50.2067119Z"), so the raw string raises ValueError.
    """
    from datetime import datetime, timezone
    text = value.strip().replace("Z", "+00:00")
    if "." in text:
        head, _, rest = text.partition(".")
        digits = ""
        for ch in rest:
            if ch.isdigit():
                digits += ch
            else:
                break
        offset = rest[len(digits):] or "+00:00"
        text = head + "." + digits[:6].ljust(6, "0") + offset
    parsed = datetime.fromisoformat(text)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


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
    p.add_argument("--registry", default="mlprojectdocker")
    p.add_argument("--image-repository", default="noncoding-genome-llm")
    p.add_argument("--allow-stale-image", action="store_true",
                   help="deploy even when research/src/logo is newer than the "
                        "container image; only correct if the model being "
                        "published needs no field that image lacks.")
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

    stale = None if a.allow_stale_image else _package_changed_after_image(
        sub, a.registry, a.image_repository)
    if stale is not None:
        package, image = stale
        say = lambda line: print(line, file=sys.stderr)
        say("")
        say("REFUSING to point the Web App at this revision.")
        say(f"  src/logo last changed : {package}")
        say(f"  container image built : {image}")
        say("The image carries its own copy of research/src/logo, so the")
        say("container would rebuild this model from an older architecture")
        say("than it was exported with. Rebuild first -- a push to main does")
        say("it, or by hand:")
        say(f"  az acr build --registry {a.registry} "
            f"--image {a.image_repository}:latest --file Dockerfile .")
        say(f"  az webapp restart --subscription {sub} "
            f"--resource-group {a.resource_group} --name {a.app_name}")
        say(f"The model IS published at {sha[:7]}; only the Web App setting was")
        say("left alone, so re-running this command afterwards is safe. Pass")
        say("--allow-stale-image to override, if the model needs no field the")
        say("image lacks.")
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
