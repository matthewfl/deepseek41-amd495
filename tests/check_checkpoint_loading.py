"""Check bounded loading and disk Engram against independent resident output."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import torch

sys.path.insert(0,str(Path(__file__).parent))
from catalog_fixture import make_checkpoint,write_header
from ds41_checkpoint import NativeCheckpoint,DiskEngramEmbedding
spec=importlib.util.spec_from_file_location('catalog_loading',Path(__file__).parents[1]/'tools/build_catalog.py')
catalog=importlib.util.module_from_spec(spec);spec.loader.exec_module(catalog)
with tempfile.TemporaryDirectory() as temp:
 root=Path(temp)/'weights'
 header,payload,expected=make_checkpoint(root)
 prefix='layers.0.engram.embed'
 for row in range(4):
  # Independent, exactly representable FP8 values and power-of-two scales.
  wname,sname=prefix+'.weight',prefix+'.scale'
  start=header[wname]['data_offsets'][0]+row*256
  codes=bytes([0x38 if i%2==0 else 0xb8 for i in range(256)])
  payload[start:start+256]=codes
  start=header[sname]['data_offsets'][0]+row*8
  payload[start:start+8]=bytes([126+row]*8)
 write_header(root,header,payload)
 db=Path(temp)/'catalog.sqlite';catalog.build_catalog(root,db,'fixture')
 checkpoint=NativeCheckpoint(db,chunk_bytes=257)
 tensor=checkpoint.tensor('embed.weight',device='cpu',max_bytes=1024)
 assert bytes(tensor.view(torch.uint8).flatten().tolist())==expected['embed.weight']
 assert checkpoint.stats()=={'payload_bytes':1024,'read_calls':4}
 try:checkpoint.tensor('embed.weight',device='cpu',max_bytes=1023)
 except MemoryError:pass
 else:raise AssertionError('unadmitted tensor allocated')
 assert checkpoint.stats()['read_calls']==4
 module=DiskEngramEmbedding(checkpoint,prefix,workers=4,max_indices=16)
 indices=torch.tensor([[3,1,3,-1,0],[2,4,2,0,1]],device='cuda')
 actual=module(indices).cpu()
 values=[]
 for row in indices.cpu().tolist():
  values.append([[((1 if i%2==0 else -1)*2**(index-1)) if 0<=index<4 else 0 for i in range(256)] for index in row])
 reference=torch.tensor(values,dtype=torch.bfloat16)
 assert torch.equal(actual.view(torch.int16),reference.view(torch.int16))
 assert module.rows_read==4 # Duplicates and masked IDs caused no extra IO.
 assert checkpoint.stats()=={'payload_bytes':1024+4*264,'read_calls':4+8}
 empty=module(torch.empty((2,0),dtype=torch.int64,device='cuda'))
 assert empty.shape==(2,0,256) and module.rows_read==4
 try:module(torch.zeros(17,dtype=torch.int64,device='cuda'))
 except ValueError:pass
 else:raise AssertionError('oversized row batch admitted')
 module.close()
 try:module(indices)
 except RuntimeError:pass
 else:raise AssertionError('closed row pool used')
 checkpoint.close()
 print(json.dumps({'status':'PASS','dense_tensor_bytes_exact':1024,'bounded_chunk_reads':4,'engram_output_values_exact':actual.numel(),'engram_unique_rows_read':4,'engram_payload_bytes':1056,'invalid_ids_zero':True,'duplicate_ids_deduplicated':True,'oversized_inputs_rejected_before_io':True,'scope':'Synthetic native checkpoint, bounded loader and disk-backed Engram module vs independently constructed resident embedding; not released-model quality or throughput'},indent=2))
