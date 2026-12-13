"""Builds and uploads the datasets on a Modal CPU container.

    modal run dataset_modal.py [--push]          # training set; uploads only with --push
    modal run dataset_modal.py --publish-eval    # test set
"""

import json  # noqa: I001 (baseline_modal sets an environment variable that modal reads on import)
from pathlib import Path

from baseline_modal import image, volume

import modal

app = modal.App("halo-build-dataset")


@app.function(
    image=image,
    cpu=4,
    memory=16384,
    volumes={"/cache": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=60 * 60,
)
def build_remote(push: bool, hub_user: str, max_prompt_tokens: int) -> dict:
    import build_dataset

    summary = build_dataset.build(
        dry_run=not push,
        hub_user=hub_user,
        max_prompt_tokens=max_prompt_tokens,
        results_dir="/cache/results",
        out_dir="/cache/data",
    )
    volume.commit()
    return summary


@app.function(image=image, cpu=4, memory=16384, volumes={"/cache": volume}, timeout=60 * 60,
              secrets=[modal.Secret.from_name("huggingface-secret")])
def publish_eval_remote(hub_user: str) -> dict:
    import publish_eval_set

    return publish_eval_set.publish(hub_user)


@app.local_entrypoint()
def main(publish_eval: bool = False, push: bool = False, hub_user: str = "Ankur110", max_prompt_tokens: int = 3072) -> None:
    if publish_eval:
        report = publish_eval_remote.remote(hub_user)
        out = Path(__file__).parent / "results" / "eval_set.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2))
        print({name: (r["questions"], f"{len(r['flagged_ids'])} flagged") for name, r in report.items()}, "->", out)
        return
    summary = build_remote.remote(push, hub_user, max_prompt_tokens)
    print(json.dumps(summary, indent=2))
