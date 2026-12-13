"""Runs eval_finance.py on a Modal H200.

    modal run --detach competition/finance/eval_modal.py --model <hf id>
    modal run competition/finance/eval_modal.py --fetch
"""

import os
import subprocess
from pathlib import Path

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal  # noqa: E402

import eval_finance  # noqa: E402

HERE = Path(__file__).parent
BASE, TRAINED = "unsloth/gpt-oss-20b-BF16", "Ankur110/gpt-oss-20b-finance-grpo-run2"

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": "/cache/hf"})
    .run_commands(
        'ln -sf "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
    )
    .add_local_python_source("eval_finance", "baseline_core")
)
volume = modal.Volume.from_name("halo-comp-cache", create_if_missing=True, version=2)
app = modal.App("halo-eval-final")


@app.function(image=image, gpu="H200", volumes={"/cache": volume}, timeout=90 * 60,
              secrets=[modal.Secret.from_name("huggingface-secret")])
def evaluate(model: str, limit: int) -> None:
    command = ["python3", eval_finance.__file__, "--model", model, "--out-dir", "/cache/results/final"]
    subprocess.run([*command, *(["--limit", str(limit)] if limit else [])], check=True)
    volume.commit()


@app.local_entrypoint()
def main(model: str = "", limit: int = 0, fetch: bool = False) -> None:
    if not fetch:
        evaluate.spawn(model or TRAINED, limit)
        print(f"started: {model or TRAINED}\n  live logs: modal app logs {app.app_id} -f")
        return
    out = HERE / "results" / "eval"
    out.mkdir(parents=True, exist_ok=True)
    for name in (BASE, TRAINED):
        stem = eval_finance.result_stem(name, eval_finance.BENCHMARKS)
        for suffix in (".summary.json", ".jsonl"):
            (out / f"{stem}{suffix}").write_bytes(b"".join(volume.read_file(f"results/final/{stem}{suffix}")))
    rows = [eval_finance.read_jsonl(out / f"{eval_finance.result_stem(n, eval_finance.BENCHMARKS)}.jsonl") for n in (BASE, TRAINED)]
    eval_finance.print_comparison(eval_finance.compare(*rows))
