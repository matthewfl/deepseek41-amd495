"""Deterministic lookup backpressure and close-during-IO cancellation check."""
import concurrent.futures
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import threading
import torch
sys.path.insert(0,str(Path(__file__).parent))
from catalog_fixture import make_checkpoint,write_header
from ds41_checkpoint import NativeCheckpoint,DiskEngramEmbedding
spec=importlib.util.spec_from_file_location('catalog_shutdown',Path(__file__).parents[1]/'tools/build_catalog.py')
catalog=importlib.util.module_from_spec(spec);spec.loader.exec_module(catalog)
with tempfile.TemporaryDirectory() as temp:
 root=Path(temp)/'weights';header,payload,_=make_checkpoint(root)
 prefix='layers.0.engram.embed'
 for name,code in [(prefix+'.weight',0x38),(prefix+'.scale',127)]:
  lo,hi=header[name]['data_offsets'];payload[lo:hi]=bytes([code])*(hi-lo)
 write_header(root,header,payload)
 db=Path(temp)/'catalog.sqlite';catalog.build_catalog(root,db,'fixture')
 checkpoint=NativeCheckpoint(db)
 module=DiskEngramEmbedding(checkpoint,prefix,workers=1,max_inflight_lookups=1)
 started,release,submitted,canceled=[threading.Event() for _ in range(4)]
 original_row=module._row
 def blocked(row):
  if row==0:
   started.set()
   if not release.wait(5):raise RuntimeError('test release timeout')
  return original_row(row)
 module._row=blocked
 original_submit=module._pool.submit;work=[]
 def capture(*args,**kwargs):
  future=original_submit(*args,**kwargs);work.append(future)
  if len(work)==4:submitted.set()
  return future
 module._pool.submit=capture
 indices=torch.tensor([0,1,2,3],dtype=torch.int64,device='cpu')
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as callers:
  lookup=callers.submit(module,indices)
  try:
   assert started.wait(5) and submitted.wait(5)
   try:module(indices)
   except RuntimeError as error:assert 'saturated' in str(error)
   else:raise AssertionError('concurrent lookup exceeded admission limit')
   work[1].add_done_callback(lambda future:canceled.set() if future.cancelled() else None)
   closing=callers.submit(module.close)
   assert canceled.wait(5),'shutdown did not cancel queued IO'
  finally:release.set()
  closing.result(timeout=5)
  try:lookup.result(timeout=5)
  except concurrent.futures.CancelledError:pass
  else:raise AssertionError('closed lookup unexpectedly completed')
 assert module.rows_read==1 and all(future.done() for future in work)
 checkpoint.close()
 print(json.dumps({'status':'PASS','max_inflight_lookups':1,'excess_lookup_rejected':True,'running_read_drained':True,'queued_reads_canceled':sum(f.cancelled() for f in work),'shutdown_and_lookup_both_returned':True,'scope':'Deterministic admission/close race with one running and three queued native Engram reads; no GPU benchmark'},indent=2))
