"""Bounded native checkpoint loading and disk-backed Engram embedding lookup.

SQLite is a metadata planner only. Every payload read uses NativeStore, with
its original source-path/header/stat checks. No model-size mapping or table
preload is used. The caller owns dense GPU tensors and their memory budget.
"""
import concurrent.futures
import json
import math
import operator
from pathlib import Path
import sqlite3
import threading
from urllib.parse import quote
import torch
from ds41_store import NativeStore
from ds41_native import NativeOps


class NativeCheckpoint:
    def __init__(self, catalog, *, chunk_bytes=64 << 20):
        self.catalog = Path(catalog).resolve()
        self.chunk_bytes = operator.index(chunk_bytes)
        if not 1 <= self.chunk_bytes <= 256 << 20:
            raise ValueError('checkpoint chunk size must be 1..256 MiB')
        self.store = NativeStore(self.catalog)
        with sqlite3.connect(f'file:{quote(str(self.catalog), safe="/")}?mode=ro', uri=True) as db:
            self.metadata = dict(db.execute('SELECT key,value FROM metadata'))
            self.tensors = {name: {'dtype': dtype, 'shape': json.loads(shape), 'bytes': size}
                            for name, dtype, shape, size in db.execute('SELECT name,dtype,shape,bytes FROM tensors')}
        self._statistics_lock = threading.Lock()
        self.payload_bytes = 0
        self.read_calls = 0
        self._native_ops = None

    def info(self, name):
        info = self.tensors[name]
        return {**info, 'shape': list(info['shape'])}

    def read(self, name, offset=0, size=0):
        part = self.store.read_tensor(name, offset, size)
        if part.metadata['source_identity'] != self.metadata['source_identity']:
            raise RuntimeError('checkpoint source identity changed')
        info = self.tensors[name]
        if part.metadata['dtype'] != info['dtype'] or part.metadata['shape'] != info['shape'] or part.metadata['total_bytes'] != info['bytes']:
            raise RuntimeError('checkpoint tensor metadata changed')
        with self._statistics_lock:
            self.payload_bytes += part.metadata['bytes']
            self.read_calls += 1
        return part

    def tensor(self, name, *, device='cuda', max_bytes):
        """Materialize one explicitly admitted dense tensor in native storage.

        max_bytes is mandatory: an Engram table or the whole expert collection
        must never be accidentally materialized by generic model loading.
        """
        info = self.info(name)
        if info['bytes'] > operator.index(max_bytes) or max_bytes < 0:
            raise MemoryError('tensor exceeds caller-admitted memory')
        types = {'I8': torch.int8, 'U8': torch.uint8, 'BF16': torch.bfloat16,
                 'F32': torch.float32, 'F8_E4M3': torch.float8_e4m3fn,
                 'F8_E8M0': torch.float8_e8m0fnu}
        dtype = types[info['dtype']]
        item_bytes = torch.empty(0, dtype=dtype).element_size()
        expected = math.prod(info['shape']) * item_bytes
        if info['bytes'] != expected:
            raise ValueError('native tensor shape/dtype byte count mismatch')
        if self.chunk_bytes < item_bytes:
            raise ValueError('chunk smaller than one tensor element')
        output = torch.empty(info['shape'], dtype=dtype, device=device)
        destination = output.view(torch.uint8).reshape(-1)
        # Byte views preserve encodings, including FP4 nibble order and FP8
        # scale bits. Uploads complete before each native slice can be freed.
        chunk_size = self.chunk_bytes // item_bytes * item_bytes
        for offset in range(0, info['bytes'], chunk_size):
            size = min(chunk_size, info['bytes'] - offset)
            part = self.read(name, offset, size)
            source = part.tensor().view(torch.uint8).reshape(-1)
            destination[offset:offset+size].copy_(source, non_blocking=False)
        return output

    def linear(self, prefix, *, max_bytes, device='cuda'):
        weight, scale = self.info(prefix+'.weight'), self.info(prefix+'.scale')
        if weight['dtype'] not in ('I8', 'F8_E4M3') or scale['dtype'] != 'F8_E8M0' or len(weight['shape']) != 2:
            raise ValueError('native linear requires FP4/FP8 weights and E8M0 scales')
        bits = 4 if weight['dtype']=='I8' else 8
        outputs, packed_inputs = weight['shape']
        inputs = packed_inputs * (2 if bits==4 else 1)
        expected = [outputs if bits==4 else (outputs+31)//32, inputs//32]
        if not inputs or inputs%32 or scale['shape'] != expected:
            raise ValueError('invalid native linear scale layout')
        admitted = operator.index(max_bytes)
        if weight['bytes'] + scale['bytes'] > admitted:
            raise MemoryError('native linear exceeds caller-admitted memory')
        w = self.tensor(prefix+'.weight', device=device, max_bytes=admitted)
        s = self.tensor(prefix+'.scale', device=device, max_bytes=admitted-weight['bytes'])
        with self._statistics_lock:
            if self._native_ops is None:
                self._native_ops = NativeOps()
        return NativeLinear(w, s, bits, self._native_ops, self.metadata['source_identity'])

    def set_native_linear_kernel(self, name):
        with self._statistics_lock:
            if self._native_ops is None:
                self._native_ops = NativeOps(linear_kernel=name)
            else:
                self._native_ops.set_linear_kernel(name)

    def native_kernel_stats(self):
        with self._statistics_lock:
            return None if self._native_ops is None else self._native_ops.kernel_stats()

    def stats(self):
        with self._statistics_lock:
            return {'payload_bytes': self.payload_bytes, 'read_calls': self.read_calls}

    def close(self):
        self.store.close()


class NativeLinear(torch.nn.Module):
    """Resident original FP4/FP8 projection; no persistent weight expansion."""
    def __init__(self, weight, scale, bits, ops, source_identity):
        super().__init__()
        self.register_buffer('weight', weight)
        self.register_buffer('scale', scale)
        self.bits, self.ops, self.source_identity = bits, ops, source_identity
        self.vendor_cache = None
        self.decode_executor = None
        self.transient_fp4 = None
        self.native_payload_bytes = weight.numel()*weight.element_size()+scale.numel()*scale.element_size()

    def forward(self, x):
        if self.bits == 8 and self.decode_executor is not None:
            result = self.decode_executor.linear(self, x)
            if result is not None:
                return result
        executor = self.transient_fp4
        if self.bits == 4 and executor is not None and executor.active and math.prod(x.shape[:-1]) >= executor.min_rows:
            result = executor.linear(self, x)
            if result is not None:
                return result
        if self.bits == 8 and self.vendor_cache is not None:
            result = self.vendor_cache.linear(self, x)
            if result is not None:
                return result
        return self.native_forward(x)

    def native_forward(self, x):
        """Canonical projection, bypassing all optional derived compute caches."""
        if self.bits == 4 and self.ops.linear_kernel == 'mxfp4_q8':
            return self.ops.fp4_q8(x.contiguous(), self.weight, self.scale)
        values, scales = self.ops.quantize(x.contiguous())
        return self.ops.linear(values, scales, self.weight, self.scale, bits=self.bits)


class DiskEngramEmbedding(torch.nn.Module):
    """Single-device Engram rows from NVMe, matching official embedding output.

    Deduplicate within a bounded lookup batch. There is no persistent row cache
    here; OS page caching remains under Linux control. IO workers only read
    native bytes; dequantization runs on the calling device after the reads.
    """
    def __init__(self, checkpoint, prefix, *, workers=4, max_indices=4096, max_inflight_lookups=4, batched_rows=False):
        super().__init__()
        self.checkpoint, self.prefix = checkpoint, prefix
        weight, scale = checkpoint.info(prefix+'.weight'), checkpoint.info(prefix+'.scale')
        if weight['dtype'] != 'F8_E4M3' or scale['dtype'] != 'F8_E8M0' or len(weight['shape']) != 2:
            raise ValueError('Engram embedding requires native FP8/E8M0 storage')
        self.num_embeddings, self.dim = weight['shape']
        if not self.num_embeddings or not self.dim or self.dim % 32 or scale['shape'] != [self.num_embeddings, self.dim//32]:
            raise ValueError('invalid Engram row/scale geometry')
        workers, max_indices = operator.index(workers), operator.index(max_indices)
        max_inflight_lookups = operator.index(max_inflight_lookups)
        if type(batched_rows) is not bool:
            raise ValueError('batched_rows must be boolean')
        self.batched_rows = batched_rows
        max_allowed = (4 << 20) if batched_rows else 65536
        if not 1 <= workers <= 32 or not 1 <= max_indices <= max_allowed or not 1 <= max_inflight_lookups <= 16:
            raise ValueError('invalid Engram IO limits')
        self.max_indices = max_indices
        self.workers = workers
        self._admission = threading.BoundedSemaphore(max_inflight_lookups)
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers, thread_name_prefix='engram-io')
        self._closed = False
        self._lock = threading.Lock()
        self.rows_read = 0

    def _row(self, row):
        weight = self.checkpoint.read(self.prefix+'.weight', row*self.dim, self.dim).read_bytes()
        scale = self.checkpoint.read(self.prefix+'.scale', row*(self.dim//32), self.dim//32).read_bytes()
        if 255 in scale:
            raise ValueError('invalid Engram E8M0 scale code')
        with self._lock:
            self.rows_read += 1
        return weight, scale

    def forward(self, indices):
        if not self._admission.acquire(blocking=False):
            raise RuntimeError('Engram IO lookup queue is saturated')
        try:
            return self._lookup(indices)
        finally:
            self._admission.release()

    def _lookup(self, indices):
        if indices.dtype not in (torch.int32, torch.int64):
            raise ValueError('Engram indices require integer tensors')
        if indices.numel() > self.max_indices:
            raise ValueError('Engram lookup batch exceeds admitted index count')
        flattened = indices.detach().cpu().reshape(-1).tolist()
        valid = sorted({i for i in flattened if 0 <= i < self.num_embeddings})
        if self.batched_rows:
            return self._forward_batched(indices, flattened, valid)
        with self._lock:
            if self._closed:
                raise RuntimeError('Engram IO is closed')
            # Submit under the close lock; shutdown cannot race submission.
            futures = [self._pool.submit(self._row, i) for i in valid]
        try:
            rows = [future.result() for future in futures]
        except BaseException:
            for future in futures:
                future.cancel()
            # Drain all running readers before a failed lookup returns.
            for future in futures:
                try:
                    future.result()
                except BaseException:
                    pass
            raise
        if rows:
            weight = torch.frombuffer(bytearray(b''.join(w for w, _ in rows)), dtype=torch.float8_e4m3fn).reshape(len(rows), self.dim).to(indices.device)
            scale = torch.frombuffer(bytearray(b''.join(s for _, s in rows)), dtype=torch.uint8).reshape(len(rows), self.dim//32).to(indices.device)
            multiplier = torch.ldexp(torch.ones_like(scale, dtype=torch.float32), scale.int()-127)
            decoded = (weight.float().reshape(len(rows), self.dim//32, 32) * multiplier.unsqueeze(-1)).reshape(len(rows), self.dim).to(torch.bfloat16)
        else:
            decoded = torch.empty((0, self.dim), dtype=torch.bfloat16, device=indices.device)
        # Invalid IDs have the official single-rank masked-zero behavior.
        zero = torch.zeros((1, self.dim), dtype=torch.bfloat16, device=indices.device)
        table = torch.cat([decoded, zero], dim=0)
        lookup = {row:i for i, row in enumerate(valid)}
        remap = torch.tensor([lookup.get(row,len(valid)) for row in flattened], dtype=torch.int64, device=indices.device)
        return table.index_select(0, remap).reshape(*indices.shape, self.dim)

    def _read_batched(self, rows):
        weight = self.checkpoint.store.read_rows(self.prefix+'.weight', self.dim, rows, workers=self.workers)
        scale = self.checkpoint.store.read_rows(self.prefix+'.scale', self.dim//32, rows, workers=self.workers)
        if weight.metadata['source_identity'] != self.checkpoint.metadata['source_identity'] or scale.metadata['source_identity'] != self.checkpoint.metadata['source_identity']:
            raise RuntimeError('Engram source identity changed')
        with self.checkpoint._statistics_lock:
            self.checkpoint.payload_bytes += weight.metadata['bytes'] + scale.metadata['bytes']
            self.checkpoint.read_calls += 2
        with self._lock:
            self.rows_read += len(rows)
        return weight, scale

    def _forward_batched(self, indices, flattened, valid):
        # A borrowed lookup slot protects shutdown while CPU batches run. One
        # future per chunk replaces per-row Python/native/catalog operations.
        with self._lock:
            if self._closed:
                raise RuntimeError('Engram IO is closed')
        decoded = []
        for begin in range(0, len(valid), 65536):
            with self._lock:
                if self._closed:
                    raise RuntimeError('Engram IO is closed')
                future = self._pool.submit(self._read_batched, valid[begin:begin+65536])
            weight_owner, scale_owner = future.result()
            values = weight_owner.tensor(device=indices.device).view(torch.float8_e4m3fn).reshape(-1, self.dim)
            scales = scale_owner.tensor(device=indices.device).reshape(-1, self.dim//32)
            if bool((scales == 255).any()):
                raise ValueError('invalid Engram E8M0 scale code')
            multiplier = torch.ldexp(torch.ones_like(scales, dtype=torch.float32), scales.int()-127)
            decoded.append((values.float().reshape(-1,self.dim//32,32)*multiplier.unsqueeze(-1)).flatten(1).to(torch.bfloat16))
        zero = torch.zeros((1, self.dim), dtype=torch.bfloat16, device=indices.device)
        table = torch.cat([*decoded, zero], dim=0)
        lookup = {row:i for i,row in enumerate(valid)}
        remap = torch.tensor([lookup.get(row,len(valid)) for row in flattened], dtype=torch.int64, device=indices.device)
        return table.index_select(0,remap).reshape(*indices.shape,self.dim)

    def close(self):
        with self._lock:
            self._closed = True
        self._pool.shutdown(wait=True, cancel_futures=True)
