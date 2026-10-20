"""Shared-budget native FP4 and explicit immutable compact expert residency.

CPU native reads use the asynchronous cache. Separate version identities share
one GPU budget; leases/events protect both tiers. Default acquire is exact FP4.
Precision manifests and owner-boundary transitions select compact versions only
when explicitly configured; this module does not decide quantization quality.
"""

from collections import OrderedDict
from dataclasses import dataclass, field
import operator
import math
import threading
import time
import torch
import torch.nn.functional as F
from ds41_checkpoint import NativeLinear
from ds41_native import NativeOps
from ds41_expert_versions import ExpertVersion
from ds41_vendor import TransientFp4Projection
from ds41_resident_coverage import ResidentCoverage


class NativeExpertModule(torch.nn.Module):
    def __init__(self, matrices, ops, identity, limit=10.0, bits=4):
        super().__init__()
        for name, (weight, scale) in matrices.items():
            setattr(self, name, NativeLinear(weight, scale, bits, ops, identity))
        if not math.isfinite(limit) or limit < 0:
            raise ValueError("invalid SwiGLU limit")
        self.limit = limit
        self.compiled_executor = None

    def forward(self, x, routing=1.0):
        if self.compiled_executor is not None:
            return self.compiled_executor(
                x,
                routing,
                self.w1.weight,
                self.w1.scale,
                self.w3.weight,
                self.w3.scale,
                self.w2.weight,
                self.w2.scale,
                self.limit,
                self.w1.bits,
            )
        return self.w2(self.calibration_hidden(x, routing))

    def calibration_hidden(self, x, routing):
        """Canonical down-projection input for activation-aware preparation."""
        if self.compiled_executor is not None:
            raise RuntimeError(
                "reference feature extraction requires uncompiled native math"
            )
        gate = self.w1(x).float()
        up = self.w3(x).float()
        if self.limit > 0:
            gate = gate.clamp_max(self.limit)
            up = up.clamp(-self.limit, self.limit)
        hidden = (F.silu(gate) * up * routing).to(torch.bfloat16)
        return hidden


@dataclass
class _Version:
    module: object
    bytes: int
    source_epoch: int
    pins: int = 0
    events: list = field(default_factory=list)
    failed: bool = False


class ExpertLease:
    def __init__(self, pool, version):
        self._pool, self._version = pool, version
        self._lock = threading.Lock()

    def execute(self, x, routing):
        return self._invoke("forward", x, routing)

    def calibration_hidden(self, x, routing):
        return self._invoke("calibration_hidden", x, routing)

    @torch.inference_mode()
    def _invoke(self, operation, x, routing):
        with self._lock:
            if self._version is None:
                raise RuntimeError("expert lease is closed")
            version = self._version
            if (
                x.device.type != "cuda"
                or x.device.index != self._pool.device
                or routing.device != x.device
            ):
                raise ValueError("expert inputs must be on the pool GPU")
            if (
                x.ndim != 2
                or routing.shape != (x.shape[0], 1)
                or routing.dtype != torch.float32
            ):
                raise ValueError("expert input/routing shape or dtype mismatch")
            try:
                with torch.cuda.device(self._pool.device):
                    if operation == "forward":
                        return version.module(x, routing)
                    return version.module.calibration_hidden(x, routing)
            finally:
                # Protect even partially submitted operations after an error.
                try:
                    with torch.cuda.device(self._pool.device):
                        event = torch.cuda.Event()
                        event.record(torch.cuda.current_stream())
                    with self._pool._lock:
                        version.events = [e for e in version.events if not e.query()]
                        version.events.append(event)
                except BaseException:
                    with self._pool._lock:
                        version.failed = True
                    raise

    def close(self):
        with self._lock:
            if self._version is not None:
                with self._pool._lock:
                    self._version.pins -= 1
                self._version = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        if hasattr(self, "_lock"):
            self.close()


class GpuExpertPool:
    def __init__(
        self,
        checkpoint,
        *,
        gpu_budget,
        cpu_budget=256 << 20,
        workers=4,
        prefetch_limit=8,
        sidecars=None,
        vendor_workspace=0,
        vendor_grouped=False,
    ):
        vendor_workspace = operator.index(vendor_workspace)
        if type(vendor_grouped) is not bool or (
            vendor_grouped and not vendor_workspace
        ):
            raise ValueError("grouped expert execution requires admitted workspace")
        if vendor_workspace < 0:
            raise ValueError("negative expert vendor workspace")
        self.transient_fp4 = (
            TransientFp4Projection(vendor_workspace, grouped=vendor_grouped)
            if vendor_workspace
            else None
        )
        if self.transient_fp4 is not None:
            self.transient_fp4.active = False
        self.checkpoint = checkpoint
        self.sidecars = sidecars
        self._source_hashes = {}
        self.device = torch.cuda.current_device()
        self.budget = operator.index(gpu_budget)
        prefetch_limit = operator.index(prefetch_limit)
        if self.budget < 0 or not 1 <= prefetch_limit <= 32:
            raise ValueError("invalid expert residency limits")
        self.prefetch_limit = prefetch_limit
        self.prefetch_window = prefetch_limit
        self.prefetch_enabled = True
        self.prefetch_budget_skips = 0
        self.io_workers = operator.index(workers)
        if not 1 <= self.io_workers <= 32:
            raise ValueError("expert IO workers must be1..32")
        self.cpu = checkpoint.store.cache(cpu_budget, workers=self.io_workers)
        self.ops = NativeOps()
        self.compiled_executor = None
        self.routed_wmma = None
        self.routed_gemv = None
        self.routed_small_gemv = False
        self.routed_decode_batches = 0
        self.routed_small_gemv_batches = 0
        self.routed_batches = 0
        self.routed_chunks = 0
        self.routed_chunk_rows = 8192
        self.routed_small_batches = False
        self.routed_small_batch_calls = 0
        self.routed_stream_groups = 0
        self.routed_streamed_batches = 0
        self.routed_wall = dict(acquire=0.0, descriptors=0.0, dispatch=0.0)
        self._lock = threading.RLock()
        self._load_lock = threading.Lock()
        self._versions = OrderedDict()
        self._preferred_versions = set()
        self._pending = {}
        self._resident = self._reserved = 0
        self._closed = False
        self.hits = self.loads = self.evictions = 0
        self.coverage = ResidentCoverage(self)

    def enable_routed_wmma(
        self,
        *,
        chunk_rows=8192,
        decode=True,
        small_batches=False,
        small_gemv=False,
        fp4_decode="scalar",
        stream_groups=0,
    ):
        """Opt-in packed grouped FFN; bound route workspace by token chunks."""
        from ds41_routed_wmma import RoutedWmma

        chunk_rows = operator.index(chunk_rows)
        stream_groups = operator.index(stream_groups)
        if not 0 <= stream_groups <= 32:
            raise ValueError("streamed expert group size must be0..32")
        if not 32 <= chunk_rows <= 32768:
            raise ValueError("routed chunk rows must be32..32768")
        if type(decode) is not bool or type(small_batches) is not bool:
            raise ValueError("decode and small-batch selections must be boolean")
        if type(small_gemv) is not bool or (
            small_gemv and not (decode and small_batches)
        ):
            raise ValueError("small GEMV requires decode and small batches")
        backend = RoutedWmma(ops=self.ops, fp4_decode=fp4_decode)
        from ds41_routed_gemv import RoutedGemv

        gemv = RoutedGemv(backend) if decode else None
        if small_gemv and gemv.glu_rows is None:
            raise RuntimeError("rebuild routed-gemv-probe for small GEMV")
        self.routed_small_gemv = small_gemv
        self.routed_chunk_rows = chunk_rows
        self.routed_small_batches = small_batches
        self.routed_wmma, self.routed_gemv = backend, gemv
        self.routed_stream_groups = stream_groups

    def _execute_routed_streamed(
        self, references, x, indices, weights, shared_fn, leases
    ):
        """First chunk overlaps native loading with gate/up; caller retires leases.

        Admission is unchanged. Errors after partial submission propagate through
        the outer event/lease cleanup; they never request a sequential retry.
        """
        started = time.monotonic()
        before = self.routed_wall.copy()
        count = indices.max().item() + 1
        limit = None

        def load_groups():
            nonlocal limit
            for first in range(0, len(references), self.routed_stream_groups):
                last = min(len(references), first + self.routed_stream_groups)
                batch = []
                phase = time.monotonic()
                for offset in range(first, last):
                    self.prefetch(
                        [
                            ref.key
                            for ref in references[offset : offset + self.prefetch_limit]
                        ]
                    )
                    lease = self.acquire_version(
                        references[offset], wait_for_inflight=True
                    )
                    leases.append(lease)
                    batch.append(lease)
                self.routed_wall["acquire"] += time.monotonic() - phase
                phase = time.monotonic()
                groups, batch_limit = self._routed_groups(
                    references[first:last], batch, count
                )
                if limit is not None and batch_limit != limit:
                    raise ValueError("grouped experts require one SwiGLU clamp")
                limit = batch_limit
                self.routed_wall["descriptors"] += time.monotonic() - phase
                yield from groups

        from itertools import chain

        pending = iter(load_groups())
        first_group = next(pending)
        chunk = min(x.shape[0], self.routed_chunk_rows)
        part = x[:chunk].contiguous()
        outputs = [
            self.routed_wmma.ffn_stream(
                chain((first_group,), pending),
                part,
                indices[:chunk].contiguous(),
                weights[:chunk].contiguous(),
                experts=count,
                limit=limit,
                shared_fn=lambda: shared_fn(part),
            )
        ]
        self.routed_chunks += 1
        if chunk < x.shape[0]:
            phase = time.monotonic()
            groups, limit = self._routed_groups(references, leases, count)
            self.routed_wall["descriptors"] += time.monotonic() - phase
            for first in range(chunk, x.shape[0], self.routed_chunk_rows):
                part = x[first : first + self.routed_chunk_rows].contiguous()
                outputs.append(
                    self.routed_wmma.ffn_groups(
                        groups,
                        part,
                        indices[first : first + self.routed_chunk_rows].contiguous(),
                        weights[first : first + self.routed_chunk_rows].contiguous(),
                        limit=limit,
                        shared_fn=lambda part=part: shared_fn(part),
                    )
                )
                self.routed_chunks += 1
        result = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
        nested = sum(
            self.routed_wall[k] - before[k] for k in ("acquire", "descriptors")
        )
        self.routed_wall["dispatch"] += max(0.0, time.monotonic() - started - nested)
        self.routed_batches += 1
        self.routed_streamed_batches += 1
        return result

    def _routed_groups(
        self, references, leases, count, *, decode=False, route_ids=None
    ):
        groups = []
        small_gemv = route_ids is not None
        route_positions = {}
        if small_gemv:
            for slot, expert in enumerate(route_ids):
                route_positions.setdefault(expert, []).append(slot)
        for bits in (2, 4):
            entries = [
                (offset if decode else ref.key[2], lease._version.module)
                for offset, (ref, lease) in enumerate(zip(references, leases))
                if (2 if ref.artifact is not None else 4) == bits
            ]
            if small_gemv:
                entries = [
                    (slot, module)
                    for expert, module in entries
                    for slot in route_positions[expert]
                ]
            if not entries:
                continue
            projections = []
            for name in ("w1", "w3", "w2"):
                admitted = [None] * count
                for expert, module in entries:
                    if (
                        getattr(module, "_routed_admission_owner", None)
                        is not self.routed_wmma._admission_identity
                    ):
                        module._routed_admission_owner = (
                            self.routed_wmma._admission_identity
                        )
                        module._routed_admissions = {}
                    if name not in module._routed_admissions:
                        linear = getattr(module, name)
                        module._routed_admissions[name] = self.routed_wmma.admit(
                            linear.weight if bits == 4 else linear.packed,
                            linear.scale if bits == 4 else None,
                            bits=bits,
                        )
                    admitted[expert] = module._routed_admissions[name]
                projections.append(self.routed_wmma.register_admitted(admitted))
            groups.append(tuple(projections))
        limits = {lease._version.module.limit for lease in leases}
        if len(limits) != 1:
            raise ValueError("grouped experts require one SwiGLU clamp")
        return groups, limits.pop()

    @torch.inference_mode()
    def execute_routed_versions(self, references, x, indices, weights, shared_fn):
        """Return None before submission when selected payload cannot fit.

        Immutable leases pin selected versions until a shared completion event
        retires all grouped projections. Descriptors exist only for this call.
        """
        decode = x.shape[0] == 1 and self.routed_gemv is not None
        small_gemv = 1 < x.shape[0] <= 16 and self.routed_small_gemv
        route_ids = None
        if self.routed_wmma is None or (
            x.shape[0] < 32 and not decode and not self.routed_small_batches
        ):
            return None
        references = tuple(references)
        if decode:
            ids = [ref.key[2] for ref in references]
            if ids != sorted(set(ids)) or len(ids) != indices.shape[1]:
                raise ValueError(
                    "decode references must be unique sorted selected experts"
                )
            selected, order = indices[0].sort()
            expected = torch.tensor(ids, device=indices.device, dtype=indices.dtype)
            if bool((selected != expected).any()):
                raise ValueError("decode references differ from gate selection")
            routing = weights[0].gather(0, order).contiguous()
        if small_gemv:
            selected, order = indices.sort(dim=1)
            route_ids = selected.flatten().cpu().tolist()
            if sorted(set(route_ids)) != sorted(ref.key[2] for ref in references):
                raise ValueError("small GEMV references differ from gate selection")
            routing = weights.gather(1, order).contiguous()
        required = sum(
            (
                self._bytes(ref.key)
                if ref.artifact is None
                else self._compact_bytes(ref)[0]
            )
            for ref in references
        )
        with self._lock:
            if required > self.budget:
                return None
            stream = (
                self.routed_stream_groups > 0
                and x.shape[0] >= 32
                and len(references) > self.routed_stream_groups
                and all(ref.artifact is None for ref in references)
                and len({ref.key for ref in references}) == len(references)
                and any(
                    ref.key not in self._versions or self._versions[ref.key].failed
                    for ref in references
                )
            )
        leases = []
        phase_started = time.monotonic()
        try:
            if stream:
                return self._execute_routed_streamed(
                    references, x, indices, weights, shared_fn, leases
                )
            try:
                for offset, ref in enumerate(references):
                    self.prefetch(
                        [
                            item.key
                            for item in references[
                                offset : offset + self.prefetch_limit
                            ]
                            if item.artifact is None
                        ]
                    )
                    leases.append(self.acquire_version(ref, wait_for_inflight=True))
            except MemoryError:
                # No compute was submitted; small-budget sequential path remains valid.
                return None
            self.routed_wall["acquire"] += time.monotonic() - phase_started
            phase_started = time.monotonic()
            count = (
                len(route_ids)
                if small_gemv
                else len(references) if decode else indices.max().item() + 1
            )
            groups, limit = self._routed_groups(
                references, leases, count, decode=decode, route_ids=route_ids
            )
            self.routed_wall["descriptors"] += time.monotonic() - phase_started
            phase_started = time.monotonic()
            outputs = []
            if decode or small_gemv:
                execute = (
                    self.routed_gemv.ffn_rows if small_gemv else self.routed_gemv.ffn
                )
                result = execute(
                    groups,
                    x.contiguous(),
                    routing,
                    limit=limit,
                    shared_fn=lambda: shared_fn(x),
                )
                if small_gemv:
                    self.routed_small_gemv_batches += 1
                else:
                    self.routed_decode_batches += 1
                self.routed_wall["dispatch"] += time.monotonic() - phase_started
                return result
            for first in range(0, x.shape[0], self.routed_chunk_rows):
                part = x[first : first + self.routed_chunk_rows].contiguous()
                outputs.append(
                    self.routed_wmma.ffn_groups(
                        groups,
                        part,
                        indices[first : first + self.routed_chunk_rows].contiguous(),
                        weights[first : first + self.routed_chunk_rows].contiguous(),
                        limit=limit,
                        shared_fn=lambda part=part: shared_fn(part),
                    )
                )
                self.routed_chunks += 1
            result = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
            self.routed_wall["dispatch"] += time.monotonic() - phase_started
            self.routed_batches += 1
            if 1 < x.shape[0] < 32:
                self.routed_small_batch_calls += 1
            return result
        finally:
            if leases:
                try:
                    with torch.cuda.device(self.device):
                        event = torch.cuda.Event()
                        event.record(torch.cuda.current_stream())
                    with self._lock:
                        for lease in leases:
                            version = lease._version
                            version.events = [
                                e for e in version.events if not e.query()
                            ]
                            version.events.append(event)
                except BaseException:
                    with self._lock:
                        for lease in leases:
                            lease._version.failed = True
                    raise
                finally:
                    for lease in leases:
                        lease.close()

    @staticmethod
    def _key(key):
        family, layer, expert = key
        layer, expert = operator.index(layer), operator.index(expert)
        if family not in ("main", "mtp") or layer < 0 or expert < 0:
            raise ValueError("invalid GPU expert key")
        return family, layer, expert

    def _bytes(self, key):
        family, layer, expert = key
        prefix = f'{"layers" if family=="main" else "mtp"}.{layer}.ffn.experts.{expert}'
        return sum(
            self.checkpoint.info(f"{prefix}.{name}.{kind}")["bytes"]
            for name in ("w1", "w2", "w3")
            for kind in ("weight", "scale")
        )

    def prefetch(self, keys):
        with self._lock:
            if self._closed:
                raise RuntimeError("GPU expert pool is closed")
            if not self.prefetch_enabled:
                return
            keys = [
                key
                for key in map(self._key, keys)
                if key not in self._versions and key not in self._pending
            ]
            if not keys:
                return
            # Lookahead is best effort. Ready futures pin their CPU payloads,
            # so a count-only window can exceed the cache's byte reservation.
            budget = self.cpu.stats()["budget_bytes"]
            charged = sum(self._bytes(key) for key in self._pending)
            for key in keys:
                if key in self._pending:
                    continue
                if len(self._pending) >= self.prefetch_window:
                    break
                size = self._bytes(key)
                if charged + size > budget:
                    self.prefetch_budget_skips += 1
                    break
                try:
                    future = self.cpu.request(key)
                except RuntimeError as error:
                    # Pressure/external pins can consume headroom since the
                    # sample. Demand reads still report failure if necessary;
                    # source-integrity and other errors must never be hidden.
                    if str(error) not in (
                        "expert cache budget is pinned or reserved",
                        "expert load exceeds budget or queue limit",
                    ):
                        raise
                    self.prefetch_budget_skips += 1
                    break
                self._pending[key] = future
                charged += size

    def set_prefetch_enabled(self, enabled, *, limit=None):
        """Bound known-route lookahead, or stop it; demand IO remains available."""
        limit = self.prefetch_limit if limit is None else operator.index(limit)
        if not 1 <= limit <= self.prefetch_limit:
            raise ValueError("prefetch window exceeds configured capacity")
        with self._lock:
            self.prefetch_window = limit
            self.prefetch_enabled = bool(enabled)
            pending = list(self._pending.items())[limit if enabled else 0 :]
            for key, _ in pending:
                del self._pending[key]
        for key, future in pending:
            try:
                self.cpu.cancel_load(key)
            finally:
                future.close()

    def set_preferred_versions(self, versions):
        """Soft eviction hints; never pin, load or change an expert version."""
        preferred = set()
        for index, version in enumerate(versions):
            if index >= 32768 or not isinstance(version, ExpertVersion):
                raise ValueError("bounded ExpertVersion preferences required")
            family, layer, expert = version.key
            prefix = f'{"layers" if family == "main" else "mtp"}.{layer}.ffn.experts.{expert}.w1.weight'
            if prefix not in self.checkpoint.tensors:
                raise ValueError("preferred expert absent from checkpoint")
            if (
                version.artifact is not None
                and version.artifact.source_identity
                != self.checkpoint.metadata["source_identity"]
            ):
                raise ValueError("preferred version belongs to another checkpoint")
            preferred.add(version.key if version.artifact is None else version)
        with self._lock:
            if self._closed:
                raise RuntimeError("GPU expert pool closed")
            self._preferred_versions = preferred

    def _trim(self, needed=0):
        # Caller holds _lock. Evict only after leases AND GPU uses retire.
        if self._resident + self._reserved + needed <= self.budget:
            return
        keys = list(self._versions)
        if self._preferred_versions:
            keys = [key for key in keys if key not in self._preferred_versions] + [
                key for key in keys if key in self._preferred_versions
            ]
        for key in keys:
            if self._resident + self._reserved + needed <= self.budget:
                break
            version = self._versions[key]
            if self.coverage.protected(key):
                continue
            if version.pins or version.failed:
                continue
            version.events = [event for event in version.events if not event.query()]
            if version.events:
                continue
            version.module = None
            self._resident -= version.bytes
            del self._versions[key]
            self.evictions += 1

    def acquire(self, key, *, wait_for_inflight=False):
        return self.acquire_version(
            ExpertVersion(self._key(key)), wait_for_inflight=wait_for_inflight
        )

    def _compact_bytes(self, reference):
        if self.sidecars is None:
            raise RuntimeError("compact expert store is not configured")
        if (
            reference.artifact.source_identity
            != self.checkpoint.metadata["source_identity"]
        ):
            raise ValueError("compact expert source identity mismatch")
        family, layer, expert = reference.key
        prefix = (
            f'{"layers" if family == "main" else "mtp"}.{layer}.ffn.experts.{expert}'
        )
        shapes = {}
        for name in ("w1", "w2", "w3"):
            info = self.checkpoint.info(f"{prefix}.{name}.weight")
            if info["dtype"] != "I8" or len(info["shape"]) != 2:
                raise ValueError("compact representation requires canonical FP4 expert")
            n, k = info["shape"]
            shapes[name] = [n, k * 2]
        self.sidecars.shapes_valid(shapes)
        return sum(n * (k // 32) * 10 for n, k in shapes.values()), shapes

    def canonical_source_hash(self, key):
        """Verified whole native-expert identity, shared by import/admission.

        Every cached part exposes the same expert-scoped SHA over all native
        projections/scales. A standalone gate tensor hash is not interchangeable.
        """
        key = self._key(key)
        if key not in self._source_hashes:
            future = self.cpu.request(key)
            source = None
            try:
                source = future.result()
                part = source.part("w1", "weight")
                if part.metadata["sha256_scope"] != "expert":
                    raise ValueError("whole native expert hash required")
                self._source_hashes[key] = part.metadata["sha256"]
            finally:
                if source is not None:
                    source.close()
                future.close()
        return self._source_hashes[key]

    def _upload_compact(self, reference, shapes):
        # Verify a canonical payload hash once per pool lifetime. A sidecar's
        # self-reported source hash is not proof of its source checkpoint.
        key = reference.key
        self.canonical_source_hash(key)
        if self._source_hashes[key] != reference.artifact.source_sha256:
            raise ValueError("compact expert canonical payload hash mismatch")
        mapped_upload = getattr(self.sidecars, "upload_mapped", None)
        if mapped_upload is not None:
            module = mapped_upload(reference, shapes, self.ops, self.device)
            if module is not None:
                return module
        artifact = self.sidecars.read_record(reference.artifact, reference.record_id)
        if artifact.shapes != shapes:
            raise ValueError("compact expert shape differs from canonical source")
        from ds41_quantize import Fp2ExpertModule

        matrices = {
            name: torch.frombuffer(bytearray(data), dtype=torch.uint8)
            .reshape(shapes[name][0], shapes[name][1] // 32, 10)
            .to(device=f"cuda:{self.device}", non_blocking=False)
            for name, data in artifact.payloads.items()
        }
        return Fp2ExpertModule(matrices, self.ops, reference.artifact.source_identity)

    def acquire_resident_version(self, reference):
        """Pin an already-ready version without IO, allocation or eviction."""
        if not isinstance(reference, ExpertVersion):
            raise ValueError("immutable ExpertVersion required")
        key = reference.key if reference.artifact is None else reference
        with self._lock:
            if self._closed:
                raise RuntimeError("GPU expert pool is closed")
            version = self._versions.get(key)
            if version is None or version.failed:
                return None
            version.pins += 1
            self._versions.move_to_end(key)
            self.hits += 1
            return ExpertLease(self, version)

    def acquire_version(self, reference, *, wait_for_inflight=False):
        if not isinstance(reference, ExpertVersion):
            raise ValueError("immutable ExpertVersion required")
        native_key = reference.key
        key = native_key if reference.artifact is None else reference

        with self._lock:
            if self._closed:
                raise RuntimeError("GPU expert pool is closed")
            if key in self._versions:
                version = self._versions[key]
                version.pins += 1
                self._versions.move_to_end(key)
                self.hits += 1
                return ExpertLease(self, version)
        # Serialize uploads, not ready-cache hits. IO can prefetch concurrently.
        with self._load_lock:
            size, shapes = (
                (self._bytes(native_key), None)
                if reference.artifact is None
                else self._compact_bytes(reference)
            )
            while True:
                with self._lock:
                    if self._closed:
                        raise RuntimeError("GPU expert pool is closed")
                    if key in self._versions:
                        version = self._versions[key]
                        version.pins += 1
                        self._versions.move_to_end(key)
                        self.hits += 1
                        return ExpertLease(self, version)
                    self._trim(size)
                    if self._resident + self._reserved + size <= self.budget:
                        self._reserved += size
                        pending = (
                            self._pending.pop(native_key, None)
                            if reference.artifact is None
                            else None
                        )
                        break
                    events = [
                        event
                        for v in self._versions.values()
                        if not v.pins and not v.failed
                        for event in v.events
                    ]
                    if not wait_for_inflight or size > self.budget or not events:
                        raise MemoryError(
                            "GPU expert budget is pinned, in flight or too small"
                        )
                # Do not hold the publication lock while GPU work completes;
                # ready hits remain usable by other streams.
                for event in events:
                    event.synchronize()
            matrices = {}
            loaded = source = snapshot = None
            lease = version = None
            reserved = True
            published = False
            try:
                if reference.artifact is not None:
                    with torch.cuda.device(self.device):
                        module = self._upload_compact(reference, shapes)
                    epoch = 0
                else:
                    if pending is None:
                        pending = self.cpu.request(key)
                    loaded = pending.result()
                    pending.close()
                    pending = None
                    if not self.cpu.publish([key]):
                        raise RuntimeError("native source publication failed")
                    snapshot = self.cpu.snapshot([key])
                    epoch = snapshot.epoch
                    source = snapshot.expert(key)
                    self._source_hashes[native_key] = source.part(
                        "w1", "weight"
                    ).metadata["sha256"]
                    loaded.close()
                    loaded = None
                    identity = None
                    with torch.cuda.device(self.device):
                        for name in ("w1", "w2", "w3"):
                            part = source.part(name, "weight")
                            if identity is None:
                                identity = part.metadata["source_identity"]
                            if identity != part.metadata["source_identity"]:
                                raise RuntimeError("expert source identity mismatch")
                            weight = part.tensor(device=f"cuda:{self.device}")
                            scale = source.part(name, "scale").tensor(
                                device=f"cuda:{self.device}"
                            )
                            matrices[name] = (weight, scale)
                        module = NativeExpertModule(matrices, self.ops, identity)
                        module.compiled_executor = self.compiled_executor
                        if self.transient_fp4 is not None:
                            for name in ("w1", "w2", "w3"):
                                getattr(module, name).transient_fp4 = self.transient_fp4
                version = _Version(module, size, epoch, pins=1)
                lease = ExpertLease(self, version)
                with self._lock:
                    if self._closed:
                        raise RuntimeError("GPU expert pool closed during upload")
                    self._versions[key] = version
                    self._resident += size
                    self._reserved -= size
                    reserved = False
                    published = True
                    self.loads += 1
                return lease
            except BaseException:
                if lease is not None:
                    lease.close()
                if version is not None and not published:
                    version.module = None
                matrices.clear()
                weight = scale = module = version = None
                raise
            finally:
                if pending is not None:
                    pending.close()
                if loaded is not None:
                    loaded.close()
                if source is not None:
                    source.close()
                if snapshot is not None:
                    snapshot.close()
                if reserved:
                    with self._lock:
                        self._reserved -= size

    def set_native_linear_kernel(self, name):
        with self._load_lock, self._lock:
            if self.compiled_executor is not None:
                raise RuntimeError(
                    "disable compiled expert execution before changing kernels"
                )
            if any(
                v.pins or any(not e.query() for e in v.events)
                for v in self._versions.values()
            ):
                raise RuntimeError(
                    "cannot change kernels while expert versions are in use"
                )
            self.ops.set_linear_kernel(name)

    def set_compiled_executor(self, executor):
        with self._load_lock, self._lock:
            if any(
                v.pins or any(not e.query() for e in v.events)
                for v in self._versions.values()
            ):
                raise RuntimeError(
                    "cannot change expert execution while versions are in use"
                )
            self.compiled_executor = executor
            for version in self._versions.values():
                if isinstance(version.module, NativeExpertModule):
                    version.module.compiled_executor = executor

    def handle_memory_pressure(self, *, severe=False, target_bytes=None):
        """Only verified severe host pressure can remove baseline coverage."""
        return self.coverage.handle_memory_pressure(
            severe=severe, target_bytes=target_bytes
        )

    def set_budget(self, bytes, *, reclaim=True):
        bytes = operator.index(bytes)
        if bytes < 0:
            raise ValueError("negative GPU budget")
        with self._lock:
            self.budget = bytes
            self._trim()
        if reclaim:
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()

    def collect(self, *, reclaim=False):
        with self._lock:
            self._trim()
        if reclaim:
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()

    def stats(self):
        with self._lock:
            return {
                "resident_coverage": self.coverage.stats(),
                "budget_bytes": self.budget,
                "host_mapped_payload_bytes": sum(
                    v.bytes
                    for v in self._versions.values()
                    if getattr(v.module, "storage_placement", None) == "host_mapped"
                ),
                "routed_batches": self.routed_batches,
                "routed_stream_groups": self.routed_stream_groups,
                "routed_streamed_batches": self.routed_streamed_batches,
                "routed_chunks": self.routed_chunks,
                "routed_decode_batches": self.routed_decode_batches,
                "routed_chunk_rows": self.routed_chunk_rows,
                "routed_small_batches": self.routed_small_batches,
                "routed_small_gemv": self.routed_small_gemv,
                "routed_fp4_decode": (
                    None if self.routed_wmma is None else self.routed_wmma.fp4_decode
                ),
                "routed_small_gemv_batches": self.routed_small_gemv_batches,
                "routed_small_batch_calls": self.routed_small_batch_calls,
                "routed_host_wall_seconds": self.routed_wall.copy(),
                "routed_timing_scope": "host wall including blocking validation/IO; dispatch can overlap GPU work; not kernel duration",
                "preferred_versions": len(self._preferred_versions),
                "resident_payload_bytes": self._resident,
                "reserved_payload_bytes": self._reserved,
                "over_budget_bytes": max(
                    0, self._resident + self._reserved - self.budget
                ),
                "versions": len(self._versions),
                "compact_versions": sum(
                    isinstance(k, ExpertVersion) for k in self._versions
                ),
                "pinned_versions": sum(v.pins > 0 for v in self._versions.values()),
                "inflight_events": sum(
                    sum(not e.query() for e in v.events)
                    for v in self._versions.values()
                ),
                "prefetch_slots": len(self._pending),
                "io_workers": self.io_workers,
                "prefetch_enabled": self.prefetch_enabled,
                "prefetch_window": self.prefetch_window if self.prefetch_enabled else 0,
                "hits": self.hits,
                "loads": self.loads,
                "evictions": self.evictions,
            }

    def close(self):
        with self._lock:
            if self.coverage.active_snapshots:
                raise RuntimeError("cannot close pool with active precision snapshots")
            self._closed = True
            self.coverage.clear()
            self._preferred_versions.clear()
            pending = list(self._pending.values())
            self._pending.clear()
        for future in pending:
            future.close()
        with self._load_lock:
            self.cpu.close()
            with torch.cuda.device(self.device):
                with self._lock:
                    for version in self._versions.values():
                        for event in version.events:
                            event.synchronize()
                    self.budget = 0
                    self._trim()
                torch.cuda.empty_cache()


class CachedMoE(torch.nn.Module):
    """Official routed accumulation with exact experts supplied on demand.

    Gate/shared modules retain their released precision. No route is skipped
    or changed to favor cache hits. GPU residency can be smaller than one
    token's complete expert set; completed experts retire as needed.
    """

    def __init__(self, gate, shared, pool, *, family, layer, dim):
        super().__init__()
        self.gate, self.shared_experts = gate, shared
        self.pool, self.family, self.layer, self.dim = pool, family, layer, dim

    @torch.inference_mode()
    def forward(self, x, image_mask=None):
        shape = x.shape
        flat = x.reshape(-1, self.dim)
        weights, indices = self.gate(
            flat, None if image_mask is None else image_mask.flatten()
        )
        cpu_indices = indices.detach().cpu()
        if getattr(self.pool, "routes", None) is not None:
            self.pool.record_routes(self.layer, cpu_indices.tolist())
        selected = sorted(set(cpu_indices.reshape(-1).tolist()))
        observing = getattr(self.pool, "observer", None) is not None
        positions = {}
        if observing:
            for position, choices in enumerate(cpu_indices.tolist()):
                for expert in choices:
                    positions.setdefault(expert, []).append(position)
        output = torch.zeros_like(flat, dtype=torch.float32)
        keys = [(self.family, self.layer, expert) for expert in selected]
        batch = getattr(self.pool, "execute_routed", None)
        if batch is not None:
            grouped = batch(keys, flat, indices, weights, self.shared_experts)
            if grouped is not None:
                if observing:
                    for key in keys:
                        row, slot = torch.where(indices == key[2])
                        self.pool.observe(
                            key, flat[row], weights[row, slot, None], positions[key[2]]
                        )
                return grouped.to(x.dtype).reshape(shape)
        for offset, key in enumerate(keys):
            self.pool.prefetch(keys[offset : offset + self.pool.prefetch_limit])
            row, slot = torch.where(indices == key[2])
            with self.pool.acquire(key, wait_for_inflight=True) as lease:
                expert_input, routing = flat[row], weights[row, slot, None]
                contribution = lease.execute(expert_input, routing)
                if observing:
                    self.pool.observe(key, expert_input, routing, positions[key[2]])
            output[row] += contribution.float()
        output += self.shared_experts(flat)
        return output.to(x.dtype).reshape(shape)
