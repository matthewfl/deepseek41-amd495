#!/usr/bin/env python3
"""Build private actual-GGML operator proof; --run requires an authorized GPU window."""
import argparse
from pathlib import Path
import subprocess

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib-dir", type=Path, required=True, help="Matching GGML shared library directory")
    parser.add_argument("--hip-lib-dir", type=Path, help="Defaults to LIB_DIR/ggml-hip")
    parser.add_argument("--output-dir", type=Path, required=True, help="Private fixture objects/binaries/logs")
    parser.add_argument("--run", action="store_true", help="Run bounded proofs under shared exclusive flock; coordinate server first")
    parser.add_argument("--pipeline", action="store_true", help="Also build/run the nine E384 pipeline cases")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    libs = args.lib_dir.resolve()
    hiplibs = (args.hip_lib_dir or libs / "ggml-hip").resolve()
    flags = ["hipcc", "-O3", "-UNDEBUG", "-DGGML_USE_HIP", "--offload-arch=gfx1151", "-std=c++20",
             "-Iruntime/deps/llama.cpp/ggml/src", "-Iruntime/deps/llama.cpp/ggml/include"]
    objects = []
    for source in ("cohort_ffn_backend_private", "check_cohort_ffn_backend"):
        obj = output / (source + ".o")
        subprocess.run(flags + ["-c", f"tests/runtime/{source}.cu", "-o", str(obj)], cwd=root, check=True)
        objects.append(str(obj))
    binary = output / "grouped-cohort-backend"
    subprocess.run(["hipcc", *objects, "-L" + str(libs), "-L" + str(hiplibs),
                    "-Wl,-rpath," + str(libs), "-Wl,-rpath," + str(hiplibs),
                    "-lggml", "-lggml-base", "-lggml-hip", "-o", str(binary)], cwd=root, check=True)
    commands = [(binary, [])]
    if args.pipeline:
        screen = output / "grouped-ffn-pipeline"
        subprocess.run(flags + ["tests/runtime/screen_grouped_ffn.cu", "-o", str(screen)], cwd=root, check=True)
        commands.append((screen, ["--fixed-three"]))
    if args.run:
        for executable, extra in commands:
            log = output / (executable.name + ".log")
            with log.open("w") as stream:
                subprocess.run(["flock", "-w120", str(Path.home() / ".cache/ds41-gpu.lock"),
                                "timeout", "90s", str(executable), *extra], cwd=root,
                               stdout=stream, stderr=subprocess.STDOUT, check=True)
            print(log.read_text(), end="")
    print(f"Private fixtures ready in {output}; production libraries untouched")

if __name__ == "__main__":
    main()
