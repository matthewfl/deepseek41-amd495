"""Compile only two changed HIP objects; relink unique readonly-baseline variants."""

import concurrent.futures
import json
import os
from pathlib import Path
import shlex
import subprocess

root = Path("/home/llm-server/ds41-resident-experts")
old = Path("/home/llm-server/ds41-lucebox-decode")
source = Path("/home/llm-server/ds41-lucebox-iq2-loader")
baseline = old / "adaptive/build-mixed"
output = Path(
    os.environ.get("DS41_PREFILL_BUILD_DIR", str(source / "adaptive/build-prefill"))
)
output.mkdir(parents=True, exist_ok=True)
commands = json.loads((baseline / "compile_commands.json").read_text())
changed = {}


def compile_one(suffix, macro):
    entry = next(e for e in commands if e["file"].endswith(suffix))
    args = shlex.split(entry["command"])
    original_obj = args[args.index("-o") + 1]
    target = output / (Path(entry["file"]).name + ".o")
    if target.exists():
        raise FileExistsError(target)
    args = [arg.replace(str(old), str(source)) for arg in args]
    args[args.index("-o") + 1] = str(target)
    if macro:
        args.append("-DDS41_IQ2_PREFILL_SIGN_PERM=1")
    with (output / (target.name + ".log")).open("w") as log:
        subprocess.run(
            args, cwd=source, stdout=log, stderr=subprocess.STDOUT, check=True
        )
    return original_obj, target


with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    futures = [
        pool.submit(compile_one, "/mmb.cu", False),
        pool.submit(compile_one, "/mmq-instance-iq2_xxs.cu", True),
    ]
    for future in futures:
        original, target = future.result()
        changed[original] = target
# Frozen lookup-only object has no MMVQ arithmetic changes. Required because
# this baseline build predates the public read-only pointer lookup API.
lookup = Path("/home/llm-server/ds41-lucebox-mmq/adaptive/build-mmq/mmvq.cu.o")
lookup_entry = next(e for e in commands if e["file"].endswith("/mmvq.cu"))
lookup_args = shlex.split(lookup_entry["command"])
changed[lookup_args[lookup_args.index("-o") + 1]] = lookup
link = subprocess.check_output(
    [
        "ninja",
        "-C",
        str(baseline),
        "-t",
        "commands",
        "deps/llama.cpp/ggml/src/ggml-hip/libggml-hip.so",
    ],
    text=True,
).splitlines()[-2]
for variant in ("mmb", "perm-mmb"):
    folder = output / variant
    folder.mkdir()
    args = shlex.split(link)[2:-2]
    for i, arg in enumerate(args):
        if arg in changed and (
            variant == "perm-mmb"
            or arg.endswith("/mmb.cu.o")
            or arg.endswith("/mmvq.cu.o")
        ):
            args[i] = str(changed[arg])
        elif arg.endswith(".o") or (arg.startswith("deps/") and ".so" in arg):
            args[i] = str(baseline / arg)
        elif arg.startswith("--dependency-file="):
            args[i] = "--dependency-file=" + str(folder / "link.d")
    args[args.index("-o") + 1] = str(folder / "libggml-hip.so.0.9.11")
    with (folder / "link.log").open("w") as log:
        subprocess.run(
            args, cwd=baseline, stdout=log, stderr=subprocess.STDOUT, check=True
        )
    (folder / "libggml-hip.so.0").symlink_to("libggml-hip.so.0.9.11")
    (folder / "libggml-hip.so").symlink_to("libggml-hip.so.0.9.11")
print(
    json.dumps(
        dict(
            status="built",
            output=str(output),
            baseline=str(baseline),
            changed={k: str(v) for k, v in changed.items()},
        )
    )
)
