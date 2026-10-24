import sys,json,pathlib,hashlib,fcntl,numpy as np,time
sys.path.insert(0,'/home/llm-server/ds41-adaptive-runtime/runtime/deps/llama.cpp/gguf-py')
from gguf import GGUFReader,GGMLQuantizationType,GGUFValueType
source=pathlib.Path('/home/llm-server/ds41-adaptive-runtime/state/prepared/e5dfeb3dfd5d252fd28da07ca39023f6f27dd1baf8a9d6a7c70f72e80ad8b22e/ds41-mtp-native-v1/model.gguf');dest=pathlib.Path('/home/llm-server/.cache/ds41-runs/mtp-chronological-q4-marked-v1/model.gguf');key='ds41.draft.fp8_activation_origins'
start=time.monotonic()
with open('/home/llm-server/.cache/ds41-gpu.lock','w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 a,b=GGUFReader(str(source)),GGUFReader(str(dest));assert set(b.fields)-set(a.fields)=={key};assert set(a.fields)-set(b.fields)==set()
 for k,v in a.fields.items():
  if k=='GGUF.kv_count':assert b.fields[k].contents()==v.contents()+1;continue
  w=b.fields[k];assert v.types==w.types and len(v.parts)==len(w.parts)
  assert all(x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes() for x,y in zip(v.parts,w.parts)),k
 field=b.fields[key];assert field.types==[GGUFValueType.ARRAY,GGUFValueType.STRING];origins=field.contents();assert len(origins)==25 and len(set(origins))==25
 assert len(a.tensors)==len(b.tensors);unchanged=[];changed=[]
 for x,y in zip(a.tensors,b.tensors):
  assert x.name==y.name and np.array_equal(x.shape,y.shape)
  if x.tensor_type==GGMLQuantizationType.MXFP8:
   assert y.tensor_type==GGMLQuantizationType.Q4_K;changed.append(x.name)
  else:
   assert x.tensor_type==y.tensor_type
   ha=hashlib.sha256(x.data).hexdigest();hb=hashlib.sha256(y.data).hexdigest();assert ha==hb,x.name
   unchanged.append({'name':x.name,'bytes':x.n_bytes,'sha256':ha})
 assert len(changed)==25 and len(unchanged)==54 and origins==changed
 result={'source':str(source),'destination':str(dest),'original_metadata_fields_equal':True,'added_metadata':{'key':key,'types':['ARRAY','STRING'],'count':len(origins),'names_match_exact_changed_tensor_order':True},'gguf_header_kv_count_increment':1,'changed':changed,'untouched':unchanged,'source_bytes':source.stat().st_size,'destination_bytes':dest.stat().st_size,'seconds':time.monotonic()-start,'old_artifacts_modified':False}
 (dest.parent/'independent-validation.json').write_text(json.dumps(result,indent=2)+'\n');print('PASS typed exact25origins, all original metadata unchanged,54 untouched payload hashes equal; seconds',result['seconds'])
