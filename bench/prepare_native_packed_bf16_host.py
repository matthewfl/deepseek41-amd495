#!/usr/bin/env python3
import pathlib,json,hashlib,shlex,shutil
p=pathlib.Path.home()/'.cache/ds41-runs/native-packed-bf16-compile-v1';root=pathlib.Path('/home/llm-server/ds41-adaptive-runtime');frozen=pathlib.Path('/home/llm-server/ds41-benchmarks/prefill1000/four128k-selector-hip-profile-v4/runtime');out=p/'qualification';out.mkdir(exist_ok=True)
manifest=json.loads((pathlib.Path.home()/'.cache/ds41-runs/iq2-selector-production-integration-v1/plan.json').read_text())
for f,h in manifest['unchanged_link_objects'].items():assert hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()==h,f
for arm in ['baseline','candidate']:
 d=out/arm;d.mkdir(exist_ok=True)
 for f in frozen.glob('*.so*'):
  if f.is_file():shutil.copy2(f,d/f.name)
link=manifest['link'][:];link[link.index('-o')+1]=str(out/'candidate/libggml-hip.so.0');i=next(i for i,x in enumerate(link)if x.endswith('/mmb.cu.o')or x.endswith('/mmb.o'));link[i]=str(p/'candidate.o')
src=pathlib.Path.home()/'.cache/ds41-runs/native-raw-prefetch-big-only/host.cpp';s=src.read_text().replace('static_assert(T == 512 || T == 1024 || T == 2048 || T == 4096);','static_assert(T == 256 || T == 682 || T == 2048);');anchor='                    selected[i] = e;';assert s.count(anchor)==1
s=s.replace(anchor,'''                    if(std::getenv("DS41_NATIVE_HEAVY")) {
                        const int global=s*T*R+i;
                        e=global%(scenario==1?8:48);
                    }
'''+anchor)
# Keep original graph/operator math and canonical replay checks. Extra observers are outside timing.
anchor='    auto enqueue = [&](bool batch) {';assert anchor in s
observer='''    auto immutable_checksum=[&]() {
        uint64_t sum=0;
        auto consume=[&](const void *device,size_t bytes) {
            std::vector<uint64_t> words((std::min(bytes,size_t(8<<20))+7)/8);
            for(size_t at=0;at<bytes;at+=8<<20) {
                size_t n=std::min(bytes-at,size_t(8<<20));
                CK(hipMemcpy(words.data(),static_cast<const char*>(device)+at,n,hipMemcpyDeviceToHost));
                for(size_t j=0;j<n/8;++j)sum=(sum<<1)|(sum>>63),sum+=words[j];
                for(size_t j=n/8*8;j<n;++j)sum+=reinterpret_cast<uint8_t*>(words.data())[j];
            }
        };
        for(size_t e=0;e<ptr.size();++e) {
            const int slot=e/E,expert=e%E,projection=slot%3;
            size_t bytes=expert<Native?size_t(projection==2?H:D)*(projection==2?D:H)/(slot<3?2:32):slot<3?ggml_row_size(projection==2?GGML_TYPE_Q2_K:GGML_TYPE_IQ2_XXS,projection==2?H:D)*(projection==2?D:H):0;
            if(bytes)consume(reinterpret_cast<const void*>(ptr[e]),bytes);
        }
        return sum;
    };
    const uint64_t immutable_before=immutable_checksum();
'''
s=s.replace(anchor,observer+anchor)
# At end, before teardown, checksum all currently referenced weight owners.
anchor='    for (void *p : owners)';assert anchor in s
s=s.replace(anchor,'    assert(immutable_before==immutable_checksum());printf("IMMUTABLE all_referenced_weights=1\\n");\n'+anchor)
host=out/'fixture.cpp';host.write_text(s)
old=json.loads((pathlib.Path.home()/'.cache/ds41-runs/native-packet-current1024-att/plan.json').read_text())['compile'];cmd=[x.replace('/home/llm-server/ds41-benchmarks/prefill1000/four128k-ring-spans-marker-profile-v1/runtime',str(frozen)) for x in old];idx=next(i for i,x in enumerate(cmd)if x.endswith('prefill_ffn_four_chunks.cpp'));cmd[idx]=str(host);cmd=[x.replace('-DDS41_PREFILL_NATIVE_EXPERTS=1','-DDS41_PREFILL_NATIVE_EXPERTS=48')for x in cmd];cmd[cmd.index('-o')+1]=str(out/'pipeline')
pins={str(f):hashlib.sha256(f.read_bytes()).hexdigest()for f in [host,p/'candidate.o',p/'candidate.hsaco',frozen/'libggml-hip.so.0',frozen/'libggml-base.so.0',frozen/'libggml.so.0']}
host_commands={}
for rows in [256,682,2048]:
 c=[('-DDS41_PREFILL_MEMBER_ROWS='+str(rows)) if x.startswith('-DDS41_PREFILL_MEMBER_ROWS=') else x for x in cmd];c[c.index('-o')+1]=str(out/('pipeline-'+str(rows)));host_commands[str(rows)]=c
plan={'host_commands':host_commands,'link':link,'link_cwd':manifest['cwd'],'host_compile':cmd,'pins':pins,'unchanged_object_count':len(manifest['unchanged_link_objects']),'heavy_rosters':['T256_uniform48_all_native_q128','T682_uniform48_all_native_q341'],'mixed_rosters':['original_uniform384','original_hot96','original_disjoint384'],'timing':'two ABBA rounds each routing mode; complete split+packed graph, report packed primary; no cost excluded','gate':'>=1.20x packed completeFFN in both native-heavy uniform48 q128/q341, both rounds same direction; full hidden/final bitexact and replay first','scope':'48 authentic native weight payloads; synthetic activations/routes, native-heavy remaps only host IDs. Not serving captured rosters; compact synthetic. All384 owner allocations retained.'};(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print(out)
