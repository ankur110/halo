"""Runs baseline_core.py on a Modal H200.

    modal run --detach baseline_modal.py --model <hf id> --task finqa --n-items 200
    modal run baseline_modal.py --fetch
"""

import json
import os
from pathlib import Path

# must be set before importing modal
os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal  # noqa: E402

import baseline_core  # noqa: E402

app = modal.App("halo-baseline")

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"

image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .env({
        "VLLM_SERVER_DEV_MODE": "0",
        "HF_HOME": "/cache/hf",
    })
    .run_commands(
        # Modal needs a `python` command
        'ln -sf "$(command -v python3)" /usr/local/bin/python',
        # nltk 3.9+ cannot load the punkt data the checker uses
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' datasets "
        "absl-py langdetect immutabledict 'nltk==3.8.1'",
        "python3 -m nltk.downloader -d /usr/share/nltk_data punkt",
        "python --version",
    )
    .add_local_python_source(
        "baseline_core", "instruction_following_eval", "build_dataset", "publish_eval_set", "baseline_modal"
    )
)

volume = modal.Volume.from_name("halo-comp-cache", create_if_missing=True, version=2)

LOCAL_RESULTS = Path(__file__).parent / "results"


@app.function(image=image, cpu=2, memory=8192, timeout=600)
def probe_image() -> dict:
    import sys

    import datasets
    import transformers
    import vllm

    from instruction_following_eval import instructions_registry, instructions_util

    no_comma = instructions_registry.INSTRUCTION_DICT["punctuation:no_comma"]("punctuation:no_comma")
    no_comma.build_description()
    ifeval_ok = no_comma.check_following("no commas here") and not no_comma.check_following("a, b")
    sentences = instructions_util.count_sentences("One sentence. Two sentences! Three?")

    return {
        "python": sys.version.split()[0],
        "vllm": vllm.__version__,
        "transformers": transformers.__version__,
        "datasets": datasets.__version__,
        "halo_patches_on_path": "/opt/vllm_patches" in os.environ.get("PYTHONPATH", ""),
        "baseline_core_imported": baseline_core.__file__,
        "ifeval_checker_ok": bool(ifeval_ok),
        "nltk_sentence_count_should_be_3": sentences,
    }


@app.function(image=image, gpu="H200", volumes={"/cache": volume}, timeout=2 * 60 * 60)
def baseline_on_gpu(model: str, tasks: str, n_items: int, k: int, max_tokens: int, seed: int) -> list[dict]:
    """Writes its results to the Volume."""
    return baseline_core.run_baseline(
        model, tasks, n_items, k, max_tokens, seed,
        results_dir="/cache/results",
        checkpoint=volume.commit,
    )


def fetch_results() -> None:
    """Downloads the summaries and prints a table."""
    LOCAL_RESULTS.mkdir(parents=True, exist_ok=True)
    try:
        entries = volume.listdir("/results")
    except Exception:
        print("no results on the Volume yet (is a job still running? check: modal app list)")
        return
    rows = []
    for entry in sorted(entries, key=lambda e: e.path):
        if not entry.path.endswith(".summary.json"):
            continue
        data = b"".join(volume.read_file(entry.path))
        (LOCAL_RESULTS / Path(entry.path).name).write_bytes(data)
        rows.append(json.loads(data))
    if not rows:
        print("no finished results yet")
        return
    cols = ["task", "model", "n_items", "k", "pass@1", "pass@8", "signal_rate", "all_wrong", "all_right",
            "truncated", "boxed_rate", "halo_strict_accuracy", "instruction_acc", "avg_completion_tokens"]
    print(" | ".join(cols))
    for r in rows:
        print(" | ".join(str(r.get(c, "")) for c in cols))
    print(f"\nsummaries copied to {LOCAL_RESULTS}")


@app.local_entrypoint()
def main(model: str = "", task: str = "dapo", n_items: int = 32, k: int = 8, max_tokens: int = 4096,
         seed: int = 0, probe: bool = False, fetch: bool = False) -> None:
    if fetch:
        fetch_results()
        return
    if probe:
        print(json.dumps(probe_image.remote(), indent=2))
        return
    if not model:
        raise SystemExit("pass --model <hf id>, or --probe for the image check, or --fetch for results")

    baseline_core.parse_tasks(task)
    call = baseline_on_gpu.spawn(model, task, n_items, k, max_tokens, seed)
    print(f"\nstarted: task={task}  model={model}  items={n_items}  k={k}  max_tokens={max_tokens}")
    print(f"function call {call.object_id}, app {app.app_id}")
    print("the job runs in the cloud; closing this terminal or losing internet does not stop it\n")
    print(f"  live logs : modal app logs {app.app_id} -f      (Ctrl+C stops watching, not the job)")
    print("  status    : modal app list                       ('stopped' = done)")
    print(f"  stop it   : modal app stop {app.app_id}")
    print("  results   : modal run baseline_modal.py --fetch")
