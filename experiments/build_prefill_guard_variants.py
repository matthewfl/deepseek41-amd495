"""Add pointer-aware MMB refusal; reuse frozen lookup-only MMVQ object."""

import json
import os
from pathlib import Path
import shlex
import subprocess

old = Path("/home/llm-server/ds41-lucebox-decode")
source = Path("/home/llm-server/ds41-lucebox-iq2-loader")
baseline = old / "adaptive/build-mixed"
out = Path(
    os.environ.get("DS41_PREFILL_BUILD_DIR", str(source / "adaptive/build-prefill"))
)
commands = json.loads((baseline / "compile_commands.json").read_text())
entry = next(e for e in commands if e["file"].endswith("/mmb.cu"))
args = shlex.split(entry["command"])
original = args[args.index("-o") + 1]
object_path = out / "mmb-guard.cu.o"
if object_path.exists():
    raise FileExistsError(object_path)
args = [arg.replace(str(old), str(source)) for arg in args]
args[args.index("-o") + 1] = str(object_path)
with (out / "mmb-guard-build.log").open("w") as log:
    subprocess.run(args, cwd=source, stdout=log, stderr=subprocess.STDOUT, check=True)
lookup = Path("/home/llm-server/ds41-lucebox-mmq/adaptive/build-mmq/mmvq.cu.o")
if not lookup.exists():
    raise FileNotFoundError(lookup)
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
for variant in ("mmb-guard", "perm-mmb-guard"):
    folder = out / variant
    folder.mkdir()
    args = shlex.split(link)[2:-2]
    for i, arg in enumerate(args):
        if arg == original:
            args[i] = str(object_path)
        elif arg.endswith("/mmvq.cu.o"):
            args[i] = str(lookup)
        elif variant.startswith("perm") and arg.endswith("/mmq-instance-iq2_xxs.cu.o"):
            args[i] = str(out / "mmq-instance-iq2_xxs.cu.o")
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
            lookup_object=str(lookup),
            variants=["mmb-guard", "perm-mmb-guard"],
        )
    )
)
