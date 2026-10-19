"""Host ABI tests: ownership, pinned snapshots, bounded reads and concurrency."""
import concurrent.futures
import gc
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest

sys.path.insert(0,str(Path(__file__).parents[1]/'python'))
sys.path.insert(0,str(Path(__file__).parent))
from ds41_store import NativeStore
from catalog_fixture import make_checkpoint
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

if __name__=='__main__':unittest.main()
