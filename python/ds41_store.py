"""Ownership-safe bindings for the validated C++ checkpoint reader/cache.

No PyTorch dependency is needed until a tensor view is requested. Cached expert
parts are copied before exposure as writable tensors; standalone tensor reads
can have zero-copy CPU views which retain their native buffer owner.
"""
import ctypes as C
import json
import operator
from pathlib import Path
import weakref
import threading


class _View(C.Structure):
    _fields_ = [('data', C.c_void_p), ('bytes', C.c_size_t),
                ('total_bytes', C.c_size_t), ('offset', C.c_size_t)] + [
        (name, C.c_char_p) for name in ('name', 'dtype', 'shape', 'source_identity', 'sha256')]


class _Library:
    def __init__(self, path=None):
        self.api = C.CDLL(str(path or Path(__file__).resolve().parents[1] / 'build/libds41_store_ffi.so'))
        p, size, integer = C.c_void_p, C.c_size_t, C.c_int
        signatures = {
            'store_abi_version': ([], C.c_uint32), 'store_error': ([], C.c_char_p), 'store_open': ([C.c_char_p], p),
            'store_close': ([p], None), 'tensor_read': ([p, C.c_char_p, size, size], p),
            'tensor_rows_read': ([p, C.c_char_p, size, C.POINTER(C.c_uint64), size, size], p),
            'tensor_release': ([p], None), 'tensor_get_view': ([p, C.POINTER(_View)], integer),
            'cache_open': ([p, size, size], p), 'cache_close': ([p], None),
            'cache_request': ([p, integer, integer, integer], p),
            'pending_release': ([p], None), 'pending_ready': ([p], integer),
            'pending_result': ([p], p), 'expert_release': ([p], None),
            'expert_part': ([p, integer, integer, C.POINTER(_View)], integer),
            'expert_retain': ([p], p),
            'cache_budget': ([p, size], integer), 'cache_publish': ([p, C.POINTER(integer), size], integer),
            'cache_snapshot': ([p, C.POINTER(integer), size], p),
            'snapshot_release': ([p], None), 'snapshot_expert': ([p, integer, integer, integer], p),
            'snapshot_epoch': ([p, C.POINTER(C.c_uint64)], integer),
            'cache_stats': ([p], C.c_char_p), 'cache_cancel': ([p, integer, integer, integer], integer),
        }
        for name, (args, result) in signatures.items():
            function = getattr(self.api, 'ds41_' + name)
            function.argtypes, function.restype = args, result
            setattr(self, name, function)
        if self.store_abi_version() != 1:
            raise RuntimeError('unsupported native store ABI version')

    def checked(self, result):
        if not result:
            raise RuntimeError(self.store_error().decode() or 'native operation failed')
        return result


def _size(value):
    value = operator.index(value)
    if not 0 <= value <= C.c_size_t(-1).value:
        raise ValueError('size outside native range')
    return value


def _id(value):
    family, layer, expert = value
    if family not in ('main', 'mtp'):
        raise ValueError('expert family must be main or mtp')
    layer, expert = operator.index(layer), operator.index(expert)
    if not 0 <= layer <= 2**31-1 or not 0 <= expert <= 2**31-1:
        raise ValueError('invalid expert identifier')
    return (family == 'mtp', layer, expert)


def _ids(values):
    values = list(values)
    if not 1 <= len(values) <= 4096:
        raise ValueError('execution boundary requires 1..4096 expert IDs')
    return (C.c_int * (3 * len(values)))(*(part for value in values for part in _id(value))), len(values)


class _Owned:
    def __init__(self, library, handle, release):
        self._condition = threading.Condition()
        self._active_calls = 0
        self._closing = False
        self._library = library
        self._handle = library.checked(handle)
        self._finalizer = weakref.finalize(self, release, handle)

    def _get(self):
        if self._closing or not self._finalizer.alive:
            raise RuntimeError('native handle is closed')
        return self._handle

    def _call(self, function, *args):
        # Pin the handle across the native call without serializing concurrent
        # pread operations. Close waits for every borrowed call to retire.
        with self._condition:
            handle = self._get()
            self._active_calls += 1
        try:
            return function(handle, *args)
        finally:
            with self._condition:
                self._active_calls -= 1
                self._condition.notify_all()

    def close(self):
        with self._condition:
            self._closing = True
            while self._active_calls:
                self._condition.wait()
            self._finalizer()


class TensorSlice:
    def __init__(self, owner, view, immutable=False):
        self._owner, self._view, self._immutable = owner, view, immutable
        self.metadata = {name: getattr(view, name).decode() for name in
                         ('name', 'dtype', 'shape', 'source_identity', 'sha256')}
        self.metadata.update(bytes=view.bytes, total_bytes=view.total_bytes, offset=view.offset,
                             sha256_scope='expert' if immutable else 'tensor_slice')
        self.metadata['shape'] = json.loads(self.metadata['shape'])

    def read_bytes(self):
        self._owner._get()
        return C.string_at(self._view.data, self._view.bytes)

    def tensor(self, *, device='cpu'):
        import torch
        self._owner._get()
        dtype_names = {'I8': 'int8', 'U8': 'uint8', 'BF16': 'bfloat16',
                       'F32': 'float32', 'F8_E4M3': 'float8_e4m3fn', 'F8_E8M0': 'float8_e8m0fnu'}
        try:
            dtype = getattr(torch, dtype_names[self.metadata['dtype']])
        except (KeyError, AttributeError) as error:
            raise ValueError('tensor dtype unsupported by this PyTorch') from error
        if not self._view.bytes:
            return torch.empty(0, dtype=dtype, device=device)
        buffer = (C.c_ubyte * self._view.bytes).from_address(self._view.data)
        buffer._native_owner = self._owner
        tensor = torch.frombuffer(buffer, dtype=dtype)
        if self._view.offset == 0 and self._view.bytes == self._view.total_bytes:
            tensor = tensor.reshape(self.metadata['shape'])
        # Cached payloads are immutable. Standalone read buffers are private
        # and may safely back writable CPU tensors; both retain their owner.
        return tensor.to(device=device, copy=self._immutable or torch.device(device).type != 'cpu', non_blocking=False)


class NativeStore(_Owned):
    def __init__(self, catalog, library=None):
        catalog = str(catalog)
        if '\x00' in catalog:
            raise ValueError('invalid catalog path')
        lib = _Library(library)
        super().__init__(lib, lib.store_open(catalog.encode()), lib.store_close)

    def read_tensor(self, name, offset=0, size=0):
        if not isinstance(name, str) or '\x00' in name:
            raise ValueError('invalid tensor name')
        lib = self._library
        handle = self._call(lib.tensor_read, name.encode(), _size(offset), _size(size))
        owner = _Owned(lib, handle, lib.tensor_release)
        view = _View()
        lib.checked(lib.tensor_get_view(owner._get(), C.byref(view)))
        return TensorSlice(owner, view)

    def read_rows(self, name, row_bytes, rows, *, workers=1):
        """Ordered gathered byte rows; shape/count belong to the packed result."""
        if not isinstance(name, str) or '\x00' in name:
            raise ValueError('invalid tensor name')
        values = []
        for row in rows:
            if len(values) == 65536:
                raise ValueError('row batch requires 1..65536 indices')
            values.append(_size(row))
        if not values:
            raise ValueError('row batch requires 1..65536 indices')
        indices = (C.c_uint64 * len(values))(*values)
        lib = self._library
        handle = self._call(lib.tensor_rows_read, name.encode(), _size(row_bytes),
                            indices, len(values), _size(workers))
        owner = _Owned(lib, handle, lib.tensor_release)
        view = _View()
        lib.checked(lib.tensor_get_view(owner._get(), C.byref(view)))
        part = TensorSlice(owner, view)
        part.metadata["sha256_scope"] = "row_batch"
        return part

    def cache(self, budget_bytes, workers=2):
        workers = operator.index(workers)
        if not 1 <= workers <= 32:
            raise ValueError('cache worker count must be 1..32')
        lib = self._library
        return NativeCache(lib, self._call(lib.cache_open, _size(budget_bytes), workers))


class NativeExpert(_Owned):
    def __init__(self, library, handle):
        super().__init__(library, handle, library.expert_release)

    def part(self, projection, kind):
        if projection not in ('w1', 'w2', 'w3') or kind not in ('weight', 'scale'):
            raise ValueError('invalid expert part')
        owner = NativeExpert(self._library, self._call(self._library.expert_retain))
        view = _View()
        self._library.checked(owner._call(self._library.expert_part, int(projection[1]), kind == 'scale', C.byref(view)))
        return TensorSlice(owner, view, immutable=True)


class NativeFuture(_Owned):
    def __init__(self, library, handle):
        super().__init__(library, handle, library.pending_release)

    def ready(self):
        return self._library.checked(self._call(self._library.pending_ready)) == 2

    def result(self):
        return NativeExpert(self._library, self._call(self._library.pending_result))


class NativeSnapshot(_Owned):
    def __init__(self, library, handle):
        super().__init__(library, handle, library.snapshot_release)

    @property
    def epoch(self):
        value = C.c_uint64()
        self._library.checked(self._call(self._library.snapshot_epoch, C.byref(value)))
        return value.value

    def expert(self, expert_id):
        return NativeExpert(self._library, self._call(self._library.snapshot_expert, *_id(expert_id)))


class NativeCache(_Owned):
    def __init__(self, library, handle):
        super().__init__(library, handle, library.cache_close)

    def request(self, expert_id):
        return NativeFuture(self._library, self._call(self._library.cache_request, *_id(expert_id)))

    def publish(self, expert_ids):
        ids, count = _ids(expert_ids)
        return self._library.checked(self._call(self._library.cache_publish, ids, count)) == 2

    def snapshot(self, expert_ids):
        ids, count = _ids(expert_ids)
        return NativeSnapshot(self._library, self._call(self._library.cache_snapshot, ids, count))

    def set_budget(self, budget_bytes):
        self._library.checked(self._call(self._library.cache_budget, _size(budget_bytes)))

    def cancel_load(self, expert_id):
        """Administrative cancellation of a shared load, not one client's wait."""
        return self._library.checked(self._call(self._library.cache_cancel, *_id(expert_id))) == 2

    def stats(self):
        return json.loads(self._library.checked(self._call(self._library.cache_stats)))
