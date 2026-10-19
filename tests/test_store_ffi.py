import hashlib
"""Host ABI tests: ownership, pinned snapshots, bounded reads and concurrency."""
import concurrent.futures
import gc
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest

sys.path.insert(0,str(Path(__file__).parents[1]/'python'))
sys.path.insert(0,str(Path(__file__).parent))
from ds41_store import NativeStore
from catalog_fixture import make_checkpoint, write_header
spec=importlib.util.spec_from_file_location('catalog_ffi',Path(__file__).parents[1]/'tools/build_catalog.py')
catalog=importlib.util.module_from_spec(spec);spec.loader.exec_module(catalog)

@unittest.skipUnless(os.environ.get('DS41_STORE_FFI'),'native store library required')
class StoreFfiTests(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
  root=Path(self.temp.name)/'weights'
  _,_,self.expected=make_checkpoint(root)
  self.db=Path(self.temp.name)/'catalog.sqlite'
  catalog.build_catalog(root,self.db,'fixture')
  self.store=NativeStore(self.db,os.environ['DS41_STORE_FFI']);self.addCleanup(self.store.close)
  self.id=('main',0,0)
  self.size=sum(len(value) for name,value in self.expected.items() if name.startswith('layers.0.ffn.experts.0.'))
 def test_slice_outlives_store(self):
  data=self.store.read_tensor('embed.weight',3,29)
  self.store.close()
  self.assertEqual(data.read_bytes(),self.expected['embed.weight'][3:32])
  self.assertEqual(data.metadata['sha256_scope'],'tensor_slice')
  with self.assertRaises(RuntimeError):self.store.read_tensor('embed.weight')
 def test_errors_are_python_exceptions(self):
  for args in [('absent',0,0),('embed.weight',999999,0),('embed.weight',0,2**30)]:
   with self.assertRaises(RuntimeError):self.store.read_tensor(*args)
  with self.assertRaises(ValueError):self.store.read_tensor('embed.weight',-1)
  cache=self.store.cache(self.size)
  self.addCleanup(cache.close)
  with self.assertRaises(RuntimeError):cache.request(('main',0,99))
  with self.assertRaises(ValueError):cache.request(('other',0,0))
  with self.assertRaises(ValueError):cache.publish([])
  with self.assertRaises(RuntimeError):cache.snapshot([self.id])
 def test_snapshot_and_part_own_independent_leases(self):
  cache=self.store.cache(self.size);self.addCleanup(cache.close)
  self.store.close() # C++ cache retains its own source store.
  future=cache.request(self.id);expert=future.result();self.assertTrue(future.ready());future.close()
  self.assertTrue(cache.publish([self.id]))
  snapshot=cache.snapshot([self.id]);self.assertGreater(snapshot.epoch,0)
  selected=snapshot.expert(self.id)
  part=selected.part('w1','weight')
  self.assertEqual(part.metadata['sha256_scope'],'expert')
  selected.close();expert.close();snapshot.close()
  cache.set_budget(0)
  self.assertEqual(cache.stats()['resident_bytes'],self.size)
  self.assertEqual(cache.stats()['over_budget_bytes'],self.size)
  self.assertEqual(part.read_bytes(),self.expected['layers.0.ffn.experts.0.w1.weight'])
  del part;gc.collect();cache.set_budget(0)
  self.assertEqual(cache.stats()['resident_bytes'],0)
  self.assertEqual(cache.stats()['over_budget_bytes'],0)
 def test_concurrent_requests_share_one_load(self):
  cache=self.store.cache(self.size);self.addCleanup(cache.close)
  def read(_):
   future=cache.request(self.id);expert=future.result();future.close()
   part=expert.part('w2','weight');expert.close()
   return part.read_bytes()
  with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
   values=list(pool.map(read,range(12)))
  self.assertEqual(values,[self.expected['layers.0.ffn.experts.0.w2.weight']]*12)
  self.assertEqual(cache.stats()['loader_calls'],1)
  cache.set_budget(0)
  self.assertEqual(cache.stats()['resident_bytes'],0)
 def test_closed_handles_reject_access(self):
  cache=self.store.cache(self.size);cache.close()
  with self.assertRaises(RuntimeError):cache.stats()
 def test_borrowed_calls_can_overlap(self):
  barrier=threading.Barrier(4)
  def borrowed(handle):
   self.assertTrue(handle)
   barrier.wait(timeout=3)
   return 1
  with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
   jobs=[pool.submit(self.store._call,borrowed) for _ in range(4)]
   self.assertEqual([job.result() for job in jobs],[1]*4)
 def test_close_racing_reads_is_safe(self):
  store=NativeStore(self.db,os.environ['DS41_STORE_FFI'])
  def read(_):
   try:return store.read_tensor('embed.weight').read_bytes()
   except RuntimeError:return None
  with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
   jobs=[pool.submit(read,i) for i in range(20)]
   store.close()
   results=[job.result() for job in jobs]
  self.assertTrue(all(x is None or x==self.expected['embed.weight'] for x in results))

 def test_row_batch_preserves_order_duplicates_and_ownership(self):
  raw=self.expected['embed.weight']
  rows=[2,0,2,1]
  expected=b''.join(raw[i*16:(i+1)*16] for i in rows)
  for workers in (1,4,32):
   part=self.store.read_rows('embed.weight',16,rows,workers=workers)
   self.assertEqual(part.read_bytes(),expected)
   self.assertEqual(part.metadata['shape'],[4,16])
   self.assertEqual(part.metadata['dtype'],'U8')
   self.assertEqual(part.metadata['sha256'],hashlib.sha256(expected).hexdigest())
  self.store.close()
  self.assertEqual(part.read_bytes(),expected)
 def test_row_batch_rejects_invalid_geometry_before_reads(self):
  for width,rows,workers in ((0,[0],1),(3,[0],1),(16,[99999],1),(16,[0],0),(16,[0],33),(2**21,[0],1)):
   with self.assertRaises(RuntimeError):
    self.store.read_rows('embed.weight',width,rows,workers=workers)
  for rows in ([],[-1],[0]*65537):
   with self.assertRaises(ValueError):self.store.read_rows('embed.weight',16,rows)
 def test_row_batch_rechecks_source_after_cached_open(self):
  self.store.read_rows('embed.weight',16,[0])
  path=self.db.parent/'weights/weights.safetensors'
  st=path.stat()
  os.utime(path,ns=(st.st_atime_ns,st.st_mtime_ns+1000000))
  with self.assertRaisesRegex(RuntimeError,'changed'):
   self.store.read_rows('embed.weight',16,[0,1],workers=4)
 def test_row_batch_concurrent_calls(self):
  def read(i):return self.store.read_rows('embed.weight',16,[i%3,0],workers=2).read_bytes()
  with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
   values=list(pool.map(read,range(12)))
  raw=self.expected['embed.weight']
  self.assertEqual(values,[raw[(i%3)*16:(i%3+1)*16]+raw[:16] for i in range(12)])

 def test_sorted_row_spans_preserve_duplicates_and_unaligned_source(self):
  raw=self.expected['embed.weight']
  rows=sorted(list(range(len(raw)))+[0,255,256,1023])
  for workers in (1,4,32):
   for order in (rows,list(reversed(rows))):
    part=self.store.read_rows('embed.weight',1,order,workers=workers)
    expected=bytes(raw[i] for i in order)
    self.assertEqual(part.read_bytes(),expected)
    self.assertEqual(part.metadata['sha256'],hashlib.sha256(expected).hexdigest())

 def test_sorted_row_spans_cross_one_mib_and_recheck_source(self):
  root=Path(self.temp.name)/'large-weights'
  header,payload,_=make_checkpoint(root)
  raw=hashlib.shake_256(b'bounded row span fixture').digest(4<<20)
  start=len(payload)
  payload.extend(raw)
  name='embed.weight'
  header[name]={'dtype':'BF16','shape':[len(raw)//16,8],
                            'data_offsets':[start,len(payload)]}
  write_header(root,header,payload)
  (root/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{k:'weights.safetensors' for k in header}}))
  db=Path(self.temp.name)/'large.sqlite'
  catalog.build_catalog(root,db,'fixture')
  store=NativeStore(db,os.environ['DS41_STORE_FFI']);self.addCleanup(store.close)
  rows=sorted(list(range(0,len(raw)//8,128))+[0,131072,262144])
  expected=b''.join(raw[i*8:(i+1)*8] for i in rows)
  for workers in (1,32):
   self.assertEqual(store.read_rows(name,8,rows,workers=workers).read_bytes(),expected)
  path=root/'weights.safetensors'
  st=path.stat();os.utime(path,ns=(st.st_atime_ns,st.st_mtime_ns+1000000))
  with self.assertRaisesRegex(RuntimeError,'changed'):
   store.read_rows(name,8,rows,workers=4)

if __name__=='__main__':unittest.main()
