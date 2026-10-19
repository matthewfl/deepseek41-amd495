"""Validate native-buffer/PyTorch ownership with actual checkpoint slices."""
import argparse
import gc
import hashlib
import json
import weakref
import torch
from ds41_store import NativeStore

p=argparse.ArgumentParser(description=__doc__);p.add_argument('--catalog',required=True);a=p.parse_args()
store=NativeStore(a.catalog)
slice=store.read_tensor('embed.weight',0,10240)
expected=slice.read_bytes();owner=weakref.ref(slice._owner)
tensor=slice.tensor()
store.close();del slice;gc.collect()
assert owner() is not None
assert bytes(tensor.view(torch.uint8).tolist())==expected
del tensor;gc.collect();assert owner() is None
store=NativeStore(a.catalog);cache=store.cache(18800640)
future=cache.request(('main',0,0));expert=future.result();future.close()
part=expert.part('w1','weight');original=part.read_bytes();part_owner=weakref.ref(part._owner)
copy=part.tensor();copy.zero_()
assert part.read_bytes()==original,'writable CPU tensor mutated cached immutable weights'
expert.close();del part;gc.collect();assert part_owner() is None
cache.set_budget(0);assert cache.stats()['resident_bytes']==0
assert (copy==0).all()
cache.close();store.close()
print(json.dumps({'status':'PASS','zero_copy_slice_bytes':10240,'slice_sha256':hashlib.sha256(expected).hexdigest(),'tensor_retains_native_owner':True,'owner_released_with_tensor':True,'cached_expert_cpu_copy_is_isolated':True,'cache_payload_after_release':0,'scope':'Native buffer lifetime and immutable cache ownership, not total runtime memory accounting'},indent=2))
