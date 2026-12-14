#!/usr/bin/env python3
"""One manual entry point for the in-repository native HTTP server."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path
import tomllib

from amd495_defaults import EXECUTOR_DEFAULTS
from gpu_lock import exclusive_gpu

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ServerConfig:
    checkpoint: Path
    prepared_model: Path | None
    hot_index: Path | None
    state: Path
    host: str = "127.0.0.1"
    port: int = 8142
    context: int = 73728
    chunk: int = 8192
    threads: int = 32
    concurrency: int = 2
    vision: bool = True
    vision_model: Path | None = None
    mtp: bool = True
    speculation_min_probability_ratio: float = 1.0
    cohort_mxfp8_hilo: str = "native_only"
    vocab_lookup: str = "binary"
    indexer_lookup: str = "exact"
    indexer_candidates: int = 16384
    draft_model: Path | None = None
    cache_directory: Path | None = None
    cache_ttl_hours: int = 24
    cache_disk_budget_mb: int = 131072

    @classmethod
    def read(cls, path: Path) -> ServerConfig:
        path = path.resolve()
        with path.open("rb") as stream:
            data = tomllib.load(stream)
        allowed = {
            "model": {"checkpoint", "prepared_model", "hot_index", "vision", "mtp", "cohort_mxfp8_hilo", "speculation_min_probability_ratio", "vocab_lookup", "indexer_lookup", "indexer_candidates"},
            "server": {"host", "port", "context", "chunk", "threads", "concurrency"},
            "adaptive": {"state"},
            "cache": {"directory", "ttl_hours", "disk_budget_mb"},
        }
        if data.keys() - allowed.keys():
            raise ValueError("unknown configuration section")
        for name, values in data.items():
            if not isinstance(values, dict) or values.keys() - allowed[name]:
                raise ValueError(f"unknown or invalid {name} settings")
        model = data.get("model", {})
        server = data.get("server", {})
        adaptive = data.get("adaptive", {})
        cache = data.get("cache", {})

        def text(value, name):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
            return value

        def location(value, name, optional=False):
            if optional and value in (None, ""):
                return None
            target = Path(text(value, name)).expanduser()
            return (path.parent / target).resolve()

        def integer(values, key, default, minimum, maximum):
            value = values.get(key, default)
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f"{key} must be an integer in {minimum}..{maximum}")
            return value

        vision = model.get("vision", True)
        if type(vision) is not bool:
            raise ValueError("model.vision must be a boolean")

        mtp = model.get("mtp", True)
        if type(mtp) is not bool:
            raise ValueError("model.mtp must be a boolean")

        ratio = model.get("speculation_min_probability_ratio", 1.0)
        if type(ratio) not in (int, float) or not 0 < ratio <= 1 or not math.isfinite(ratio):
            raise ValueError("model.speculation_min_probability_ratio must be a number in (0,1]")
        if ratio < 1 and not mtp:
            raise ValueError("speculation_min_probability_ratio < 1 requires model.mtp=true")

        cohort_mxfp8_hilo = model.get("cohort_mxfp8_hilo", "native_only")
        if cohort_mxfp8_hilo not in ("native_only", "experimental_q12_hilo"):
            raise ValueError("model.cohort_mxfp8_hilo must be native_only or experimental_q12_hilo")

        vocab_lookup = model.get("vocab_lookup", "binary")
        if vocab_lookup not in ("binary", "exact"):
            raise ValueError("model.vocab_lookup must be binary or exact")

        indexer_lookup = model.get("indexer_lookup", "exact")
        if indexer_lookup not in ("binary", "exact"):
            raise ValueError("model.indexer_lookup must be binary or exact")

        state_directory=location(adaptive.get("state", "../state"), "adaptive.state")
        config = cls(
            cache_directory=location(cache.get("directory", str(state_directory / "kv-cache")),
                                     "cache.directory", True),
            cache_ttl_hours=integer(cache, "ttl_hours", 24, 0, 87600),
            cache_disk_budget_mb=integer(cache, "disk_budget_mb", 131072, 1, 2147483647),
            vision=vision,
            mtp=mtp,
            cohort_mxfp8_hilo=cohort_mxfp8_hilo,
            speculation_min_probability_ratio=float(ratio),
            vocab_lookup=vocab_lookup,
            indexer_lookup=indexer_lookup,
            indexer_candidates=integer(model, "indexer_candidates", 16384, 512, 16384),
            checkpoint=location(model.get("checkpoint"), "model.checkpoint"),
            prepared_model=location(model.get("prepared_model"), "model.prepared_model", True),
            hot_index=location(model.get("hot_index"), "model.hot_index", True),
            state=state_directory,
            host=text(server.get("host", "127.0.0.1"), "server.host"),
            port=integer(server, "port", 8142, 1, 65535),
            context=integer(server, "context", 73728, 128, 524288),
            chunk=integer(server, "chunk", 8192, 6, 8192),
            threads=integer(server, "threads", 32, 1, 32),
            concurrency=integer(server, "concurrency", 2, 1, 4),
        )
        if config.cohort_mxfp8_hilo == "experimental_q12_hilo" and (not config.mtp or config.concurrency != 4):
            raise ValueError("experimental_q12_hilo requires model.mtp=true and server.concurrency=4")
        if config.chunk > config.context:
            raise ValueError("chunk must not exceed context")
        return config

    def prepared(self, converter: Path) -> ServerConfig:
        from prepare_checkpoint import prepare, prepare_draft, prepare_vision
        config = self
        if config.prepared_model is None:
            model, index = prepare(self.checkpoint, self.state, converter, self.threads)
            config = replace(config, prepared_model=model, hot_index=index)
        elif config.hot_index is not None:
            # The native loader checks the target against the expert catalog.
            # Also bind that catalog to the source used to prepare draft and vision.
            index = json.loads(config.hot_index.read_text())
            source_root = index.get("source_root") if isinstance(index, dict) else None
            official_index = self.checkpoint / "model.safetensors.index.json"
            if (
                not isinstance(source_root, str)
                or Path(source_root).resolve() != self.checkpoint
                or index.get("index_sha256") != hashlib.sha256(official_index.read_bytes()).hexdigest()
            ):
                raise ValueError("imported expert index does not match model.checkpoint")
        if config.vision:
            projector = prepare_vision(self.checkpoint, self.state)
            config = replace(config, vision_model=projector)
        if config.mtp:
            draft = prepare_draft(self.checkpoint, self.state, converter, self.threads)
            config = replace(config, draft_model=draft)
        return config

    def command(self, binary: Path) -> list[str]:
        if self.prepared_model is None:
            raise ValueError(
                "Checkpoint preparation must finish before constructing the executor command."
            )
        if self.mtp and self.draft_model is None:
            raise ValueError("MTP requires completed draft preparation")
        return [
            str(binary), str(self.prepared_model),
            *(["--mmproj", str(self.vision_model)] if self.vision_model else []),
            "--host", self.host, "--port", str(self.port),
            "--target-device", "hip:0", "--max-ctx", str(self.context),
            "--ds4-prefill", "dense", "--chunk", str(self.chunk),
            "--max-concurrency", str(self.concurrency),
            "--ds41-cohort-hilo", self.cohort_mxfp8_hilo,
            # Paged admission already reserves eight retained checkpoints plus
            # active captures (common/paged_attention_config.h). A completion
            # must not evict the other conversation while its own source is held.
            "--prefix-cache-slots", str(2 * self.concurrency),
            "--disk-prefix-cache", "full" if self.cache_directory else "off",
            "--kv-cache-ttl-hours", str(self.cache_ttl_hours),
        ] + (["--kv-cache-dir", str(self.cache_directory),
              "--kv-cache-budget-mb", str(self.cache_disk_budget_mb)] if self.cache_directory else []) + (
                  ["--draft", str(self.draft_model)] if self.mtp else [])

    def environment(self, inherited: dict[str, str], *, profile: bool = False) -> dict[str, str]:
        # Historical shell flags must not silently change the selected engine.
        env = {key: value for key, value in inherited.items()
               if not key.startswith(("LUCE_", "GGML_", "DS41_"))
               and key != "LD_LIBRARY_PATH"}
        env.update(EXECUTOR_DEFAULTS)
        env["LUCE_DS41_SPEC_MIN_PROB_RATIO"] = str(self.speculation_min_probability_ratio)
        env["LUCE_DS41_VOCAB"] = self.vocab_lookup
        env["LUCE_DS41_INDEXER_BINARY_CANDIDATES"] = (
            str(self.indexer_candidates) if self.indexer_lookup == "binary" else "0")
        if profile:
            # Opt in after sanitization; shell leftovers must not enable tracing.
            env["LUCE_DS4_ROCTX"] = "1"
            # An explicitly requested external SDK may live outside /opt/rocm.
            # Normal serving still strips inherited library search overrides.
            if inherited.get("LD_LIBRARY_PATH"):
                env["LD_LIBRARY_PATH"] = inherited["LD_LIBRARY_PATH"]
        if self.mtp:
            # The device carve cannot hold a second 7.4GiB weight buffer.
            # Use the existing single pinned, GPU-visible copy; never its
            # legacy mirrored/swap path. Physical admission still applies.
            env["LUCE_DS41_MTP_HOST_MAPPED"] = "1"
            env["LUCE_DS4_DRAFT_SWAP"] = "0"
            # Baseline greedy DSpark profile: fixed seed + two candidates,
            # official activation/BF16/RoPE boundaries and raw target features.
            env.update(LUCE_DS4_SPEC_Q="3", LUCE_DS4_ADAPTIVE_WIDTH="0",
                       LUCE_DS4_CONFIDENCE_WIDTH="0",
                       LUCE_DS41_DSPARK_REFERENCE_LINEAR="1",
                       LUCE_DS41_DSPARK_INPUT_RMS="0")
        strict_mtp = (self.mtp
                      and self.speculation_min_probability_ratio == 1
                      and self.indexer_lookup == "exact")
        # Target workspace and bulk prompt processing are serving requirements,
        # independent of a benchmark context or the proposal/acceptance policy.
        # Native startup derives and admits owners for the actual geometry.
        env.update(
            LUCE_DS41_PAGED_MAP_BUCKETS="1", LUCE_DS41_SHARE_PAGED_MAP_INPUTS="1",
            LUCE_DS41_INDEXER_DIRECT_PAGED_B="1",
            GGML_CUDA_MLA_STREAM_WMMA_SPLITS="5",
            GGML_CUDA_MLA_PAGED_WMMA_HEAD_GROUPS="1",
            GGML_CUDA_EAGER_POOL_ARENA="1", GGML_CUDA_EAGER_REPLAY="1",
            LUCE_DS4_FUSE_ROUTER="1", LUCE_DS41_HIP_BLOCKING_WAIT="1",
            LUCE_DS41_STATIC_NORM_MIRRORS="1", LUCE_DS41_BATCHED_VOCAB="1")
        if strict_mtp:
            # Preserve the separately qualified proposal/acceptance policy.
            # Four-stream joint execution additionally requires native startup
            # admission; these flags alone never authorize a wider graph.
            env.update(
                LUCE_DS4_SPEC_Q="3", LUCE_DS4_ADAPTIVE_WIDTH="1",
                LUCE_DS4_CONFIDENCE_WIDTH="1", LUCE_DS41_DRAFT_BLOCK_SIZE="2",
                LUCE_DS41_ENGRAM_SEED_READ_AHEAD="1",
                LUCE_DS41_RESERVE_NATIVE_REPLACEMENT="0",
                LUCE_DS41_NORMALIZE_ROUTE_FREQUENCY="0",
                LUCE_DS41_DRAFT_VOCAB_CANDIDATES="1024",
                LUCE_DS41_DSPARK_REFERENCE_QAT="0")
        env["OMP_NUM_THREADS"] = str(self.threads)
        env["LUCE_DS41_EXPERT_SIDECARS"] = str(self.state / "experts")
        # Server-owned provenance for payload-free startup planning.
        env["LUCE_DS41_CHECKPOINT_CATALOG"] = str(self.state / "checkpoint.sqlite")
        if self.hot_index is not None:
            env["LUCE_DS41_NATIVE_HOT_INDEX"] = str(self.hot_index)
        return env

    def check_inputs(self, binary: Path) -> None:
        if not self.checkpoint.is_dir():
            raise ValueError(f"official checkpoint directory does not exist: {self.checkpoint}")
        self.command(binary)
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise ValueError(f"build the in-repository server first: {binary}")
        if not self.prepared_model.is_file():
            raise ValueError(f"prepared model does not exist: {self.prepared_model}")
        if self.mtp and not self.draft_model.is_file():
            raise ValueError(f"prepared MTP model does not exist: {self.draft_model}")
        if self.hot_index is None or not self.hot_index.is_file():
            raise ValueError("model.hot_index must name the official expert source index")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/local.toml")
    parser.add_argument("--check", action="store_true", help="validate configuration without loading a model")
    parser.add_argument("--profile", action="store_true",
                        help="emit ROCTX ranges for an external profiler; does not collect a trace itself")
    args = parser.parse_args()
    try:
        config = ServerConfig.read(args.config)
        if args.check:
            print(json.dumps({"configuration": "valid", "checkpoint": str(config.checkpoint),
                              "startup_quantization": "server-owned",
                              "prepared_model_import": config.prepared_model is not None,
                              "scope": "schema only; model files and inference not checked"}, indent=2))
            return
        binary = ROOT / "build/server/ds41-server"
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise ValueError(f"build the in-repository server first: {binary}")
        os.umask(0o077) # Prepared state and retained conversation tokens belong to this user.
        config = config.prepared(binary.parent / "ds41-checkpoint-converter")
        config.check_inputs(binary)
        (config.state / "experts").mkdir(parents=True, exist_ok=True)
        with exclusive_gpu(inherit=True):
            os.execve(binary, config.command(binary),
                      config.environment(dict(os.environ), profile=args.profile))
    except (ValueError, OSError, ImportError, subprocess.CalledProcessError, tomllib.TOMLDecodeError) as exc:
        parser.exit(2, f"ds41: {exc}\n")


if __name__ == "__main__":
    main()
