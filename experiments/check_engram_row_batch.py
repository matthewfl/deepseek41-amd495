"""Real Engram byte-row I/O comparison; no GPU/model or inference TPS claim."""
import hashlib
import json
from pathlib import Path
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from ds41_checkpoint import NativeCheckpoint, DiskEngramEmbedding

checkpoint=NativeCheckpoint('cache/official-1017.sqlite')
embedding=DiskEngramEmbedding(checkpoint,'layers.1.engram.embed',workers=32)
records=[]
try:
    rng=random.Random(4951017)
    rows=sorted(rng.sample(range(embedding.num_embeddings),4096))
    teacher=None
    for mode in ('python','batch','batch','python'):
        start=time.monotonic()
        if mode=='python':
            with ThreadPoolExecutor(max_workers=32) as workers:
                parts=list(workers.map(embedding._row,rows))
            weight=b''.join(w for w,_ in parts)
            scales=b''.join(s for _,s in parts)
        else:
            weight=checkpoint.store.read_rows('layers.1.engram.embed.weight',embedding.dim,rows,workers=32).read_bytes()
            scales=checkpoint.store.read_rows('layers.1.engram.embed.scale',embedding.dim//32,rows,workers=32).read_bytes()
        seconds=time.monotonic()-start
        digest=hashlib.sha256(weight+scales).hexdigest()
        if teacher is None:teacher=digest
        assert digest==teacher
        record=dict(mode=mode,rows=len(rows),seconds=seconds,payload_bytes=len(weight)+len(scales),sha256=digest,source_identity=checkpoint.metadata['source_identity'])
        records.append(record)
        print(json.dumps(record),flush=True)
    for count in (16384,65536):
        rows=sorted(rng.sample(range(embedding.num_embeddings),count))
        start=time.monotonic()
        weight=checkpoint.store.read_rows('layers.1.engram.embed.weight',embedding.dim,rows,workers=32)
        scales=checkpoint.store.read_rows('layers.1.engram.embed.scale',embedding.dim//32,rows,workers=32)
        record=dict(mode='batch_larger',rows=count,seconds=time.monotonic()-start,payload_bytes=weight.metadata['bytes']+scales.metadata['bytes'],weight_sha256=weight.metadata['sha256'],scale_sha256=scales.metadata['sha256'])
        records.append(record)
        print(json.dumps(record),flush=True)
    Path('records/engram-row-batch.json').write_text(json.dumps(dict(scope='CPU row I/O; matched byte outputs; ordered A/B/B/A with OS cache effects',records=records),indent=2)+'\n')
finally:
    embedding.close()
    checkpoint.close()
