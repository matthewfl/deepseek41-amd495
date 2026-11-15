#include <hip/hip_runtime.h>
#include "ds41-prefill-journal.cuh"
#include "ds41-sample-capture.cuh"
#include <cassert>
#include <cstdio>
#include <vector>
#define OK(x) assert((x)==hipSuccess)
int main(){
 constexpr int E=6,L=2,N=64,D=5120;const size_t stride=2*E+sizeof(ds41_sample_tail)/8,bytes=L*stride*8;
 hipStream_t stream;OK(hipStreamCreate(&stream));
 uint64_t*local,*global,*epochs;float*input,*weight;int32_t*ids;uint8_t*formats;int*invalid;
 std::vector<uint8_t>format_values(E,16);OK(hipMalloc(&formats,E));OK(hipMemcpy(formats,format_values.data(),E,hipMemcpyHostToDevice));
 OK(hipMalloc(&epochs,L*8));uint64_t expected_epochs[L]={100,101};OK(hipMemcpy(epochs,expected_epochs,L*8,hipMemcpyHostToDevice));OK(hipMalloc(&local,bytes));OK(hipMalloc(&global,bytes));OK(hipMalloc(&input,N*D*4));OK(hipMalloc(&weight,N*E*4));OK(hipMalloc(&ids,N*E*4));OK(hipMalloc(&invalid,4));
 std::vector<uint64_t>initial(L*stride),temporary(L*stride),read(L*stride);
 std::vector<float>x(N*D),weights(N*E,1);std::vector<int32_t>selected(N*E);
 for(int t=0;t<N;++t){for(int d=0;d<D;++d)x[t*D+d]=float(t)+float(d)/D;for(int r=0;r<E;++r)selected[t*E+r]=r;}
 OK(hipMemcpy(input,x.data(),x.size()*4,hipMemcpyHostToDevice));OK(hipMemcpy(weight,weights.data(),weights.size()*4,hipMemcpyHostToDevice));OK(hipMemcpy(ids,selected.data(),selected.size()*4,hipMemcpyHostToDevice));
 for(int layer=0;layer<L;++layer){auto*counts=initial.data()+layer*stride;for(int e=0;e<E;++e){counts[e]=17;counts[E+e]=(e%2?0:9);}auto*tail=reinterpret_cast<ds41_sample_tail*>(counts+2*E);tail->magic=DS41_SAMPLE_MAGIC;tail->enabled=1;tail->counter=17;tail->cadence=32;}
 auto reset=[&]{std::fill(temporary.begin(),temporary.end(),0);for(int layer=0;layer<L;++layer){auto*tail=reinterpret_cast<ds41_sample_tail*>(temporary.data()+layer*stride+2*E);tail->magic=DS41_SAMPLE_MAGIC;tail->enabled=1;tail->request_hash=32;tail->base_position=64;tail->epoch=100+layer;tail->cadence=32;}OK(hipMemcpyAsync(local,temporary.data(),bytes,hipMemcpyHostToDevice,stream));};
 auto capture=[&](int layer){auto*base=local+layer*stride;ds41_capture_prefill_slice<<<1,256,0,stream>>>(base,reinterpret_cast<ds41_sample_tail*>(base+2*E),input,ids,weight,formats,E,N);OK(hipGetLastError());};
 auto merge=[&]{OK(hipMemsetAsync(invalid,0,4,stream));ds41_validate_prefill_journal<<<1,256,0,stream>>>(local,stride,E,L,N,epochs,invalid);ds41_merge_prefill_journal<<<L,256,0,stream>>>(global,local,stride,E,invalid);OK(hipGetLastError());OK(hipStreamSynchronize(stream));};
 OK(hipMemcpy(global,initial.data(),bytes,hipMemcpyHostToDevice));reset();capture(0);
 // A yielded partial pass cannot publish ANY layer, including the finished one.
 merge();int flag=0;OK(hipMemcpy(&flag,invalid,4,hipMemcpyDeviceToHost));assert(flag==1);OK(hipMemcpy(read.data(),global,bytes,hipMemcpyDeviceToHost));assert(read==initial);
 // Ordinary committed decode occurs while this prefill journal is tentative.
 // Simulate its retained evidence without touching the tentative storage.
 for(int layer=0;layer<L;++layer){auto*base=initial.data()+layer*stride;for(int e=0;e<E;++e)base[e]+=3;reinterpret_cast<ds41_sample_tail*>(base+2*E)->counter+=3;}
 OK(hipMemcpy(global,initial.data(),bytes,hipMemcpyHostToDevice));
 // Cancellation discards local. Existing decoder evidence remains byteexact.
 reset();OK(hipMemcpy(read.data(),global,bytes,hipMemcpyDeviceToHost));assert(read==initial);
 // Every layer can be internally valid yet belong to a different chunk.
 // Reject request/base/publication-epoch/cadence mismatches before ANY merge.
 for(int mismatch=0;mismatch<5;++mismatch){
  reset();capture(0);capture(1);OK(hipStreamSynchronize(stream));
  OK(hipMemcpy(temporary.data(),local,bytes,hipMemcpyDeviceToHost));
  auto*tail=reinterpret_cast<ds41_sample_tail*>(temporary.data()+stride+2*E);
  if(mismatch==0){++tail->request_hash;for(auto&r:tail->records)r.request_hash=tail->request_hash;}
  if(mismatch==1){++tail->base_position;for(auto&r:tail->records)++r.position;}
  if(mismatch==2){++tail->epoch;for(auto&r:tail->records)r.precision_epoch=tail->epoch;}
  if(mismatch==3)++tail->cadence;
  if(mismatch==4)tail->records[0].formats[0]=7;
  OK(hipMemcpyAsync(local,temporary.data(),bytes,hipMemcpyHostToDevice,stream));merge();
  OK(hipMemcpy(&flag,invalid,4,hipMemcpyDeviceToHost));assert(flag==1);
  OK(hipMemcpy(read.data(),global,bytes,hipMemcpyDeviceToHost));assert(read==initial);
 }
 reset();capture(0);capture(1);merge();OK(hipMemcpy(&flag,invalid,4,hipMemcpyDeviceToHost));assert(flag==0);OK(hipMemcpy(read.data(),global,bytes,hipMemcpyDeviceToHost));
 for(int layer=0;layer<L;++layer){auto*base=read.data()+layer*stride;for(int e=0;e<E;++e){assert(base[e]==20+N);assert(base[E+e]==uint64_t(e%2?0:9));}auto*tail=reinterpret_cast<ds41_sample_tail*>(base+2*E);assert(tail->counter==20+N);for(auto&record:tail->records){assert(record.position>=64&&record.position<128&&record.position%32==0);assert(record.sequence==20+(record.position-64)+1);assert(record.precision_epoch==uint64_t(100+layer));assert(record.values[0]==float(record.position-64));for(auto format:record.formats)assert(format==16);}}
 // Actual mixed tables: native observations and sampled precision follow
 // the executing expert format, not an assumed compact-only snapshot.
 for(int e=0;e<E;++e)format_values[e]=(e%3==0?1:e%3==1?4:16);
 OK(hipMemcpy(formats,format_values.data(),E,hipMemcpyHostToDevice));
 OK(hipMemcpy(global,initial.data(),bytes,hipMemcpyHostToDevice));
 reset();capture(0);capture(1);merge();OK(hipMemcpy(&flag,invalid,4,hipMemcpyDeviceToHost));assert(flag==0);
 OK(hipMemcpy(read.data(),global,bytes,hipMemcpyDeviceToHost));
 for(int layer=0;layer<L;++layer){auto*base=read.data()+layer*stride;
  for(int e=0;e<E;++e){assert(base[e]==initial[layer*stride+e]+N);assert(base[E+e]==initial[layer*stride+E+e]+uint64_t(format_values[e]==4?N:0));}
  auto*tail=reinterpret_cast<ds41_sample_tail*>(base+2*E);
  for(const auto&record:tail->records)for(int r=0;r<E;++r)assert(record.formats[r]==format_values[record.ids[r]]);
 }
 // Native count cannot exceed total observations; failed validation is atomic.
 OK(hipMemcpy(temporary.data(),local,bytes,hipMemcpyDeviceToHost));temporary[E]=temporary[0]+1;
 OK(hipMemcpyAsync(local,temporary.data(),bytes,hipMemcpyHostToDevice,stream));
 auto before=read;merge();OK(hipMemcpy(&flag,invalid,4,hipMemcpyDeviceToHost));assert(flag==1);
 OK(hipMemcpy(read.data(),global,bytes,hipMemcpyDeviceToHost));assert(read==before);
 puts("PASS mixed1/4/16 actual-format nativehistograms/samples; native>total rejects atomically");
 // Honest pruned manifests: layer1 has a suffix interval or no FFN work.
 uint64_t *ranges; OK(hipMalloc(&ranges,L*16));
 for(int kept : {16,0}) {
  reset(); capture(0); OK(hipStreamSynchronize(stream));
  OK(hipMemcpy(temporary.data(),local,bytes,hipMemcpyDeviceToHost));
  auto *tail=reinterpret_cast<ds41_sample_tail*>(temporary.data()+stride+2*E);
  tail->base_position=kept?96:128;
  OK(hipMemcpyAsync(local,temporary.data(),bytes,hipMemcpyHostToDevice,stream));
  if(kept) ds41_capture_prefill_slice<<<1,256,0,stream>>>(local+stride,
      reinterpret_cast<ds41_sample_tail*>(local+stride+2*E),input+32*D,ids+32*E,weight+32*E,formats,E,kept);
  uint64_t intervals[]={64,N,uint64_t(kept?96:128),uint64_t(kept)};
  OK(hipMemcpyAsync(ranges,intervals,sizeof(intervals),hipMemcpyHostToDevice,stream));
  OK(hipMemsetAsync(invalid,0,4,stream));
  ds41_validate_prefill_journal<<<1,256,0,stream>>>(local,stride,E,L,N,epochs,invalid,ranges);
  OK(hipStreamSynchronize(stream)); OK(hipMemcpy(&flag,invalid,4,hipMemcpyDeviceToHost)); assert(flag==0);
  // A dishonest executed count or out-of-chunk base must fail before merge.
  for(int mismatch=0;mismatch<2;++mismatch) {
   auto bad=std::vector<uint64_t>(intervals,intervals+4);
   if(mismatch==0)++bad[3]; else bad[2]=129;
   OK(hipMemcpyAsync(ranges,bad.data(),L*16,hipMemcpyHostToDevice,stream));
   OK(hipMemsetAsync(invalid,0,4,stream));
   ds41_validate_prefill_journal<<<1,256,0,stream>>>(local,stride,E,L,N,epochs,invalid,ranges);
   OK(hipStreamSynchronize(stream)); OK(hipMemcpy(&flag,invalid,4,hipMemcpyDeviceToHost)); assert(flag==1);
  }
 }
 // Minimum bulk continuation band: six rows in a mixed resident table.
 // Every precision counts as a route; only actual FP4 contributes native.
 reset();OK(hipMemcpyAsync(global,initial.data(),bytes,hipMemcpyHostToDevice,stream));
 for(int layer=0;layer<L;++layer) {
  auto*base=local+layer*stride;
  ds41_capture_prefill_slice<<<1,256,0,stream>>>(base,
      reinterpret_cast<ds41_sample_tail*>(base+2*E),input,ids,weight,formats,E,6,invalid);
  OK(hipGetLastError());OK(hipStreamSynchronize(stream));
  OK(hipMemcpy(&flag,invalid,4,hipMemcpyDeviceToHost));assert(flag==1);
 }
 uint64_t six_intervals[]={64,6,64,6};
 OK(hipMemcpyAsync(ranges,six_intervals,sizeof(six_intervals),hipMemcpyHostToDevice,stream));
 OK(hipMemsetAsync(invalid,0,4,stream));
 ds41_validate_prefill_journal<<<1,256,0,stream>>>(local,stride,E,L,6,epochs,invalid,ranges);
 ds41_merge_prefill_journal<<<L,256,0,stream>>>(global,local,stride,E,invalid);
 OK(hipStreamSynchronize(stream));OK(hipMemcpy(&flag,invalid,4,hipMemcpyDeviceToHost));assert(flag==0);
 OK(hipMemcpy(read.data(),global,bytes,hipMemcpyDeviceToHost));
 for(int layer=0;layer<L;++layer)for(int e=0;e<E;++e) {
  assert(read[layer*stride+e]==initial[layer*stride+e]+6);
  assert(read[layer*stride+E+e]==initial[layer*stride+E+e]+uint64_t(format_values[e]==4?6:0));
 }
 // Unsupported payloads still fail before any local counter or sample write.
 format_values[0]=7;OK(hipMemcpy(formats,format_values.data(),E,hipMemcpyHostToDevice));
 reset();capture(0);OK(hipStreamSynchronize(stream));
 OK(hipMemcpy(read.data(),local,bytes,hipMemcpyDeviceToHost));assert(read==temporary);
 format_values[0]=1;OK(hipMemcpy(formats,format_values.data(),E,hipMemcpyHostToDevice));
 // Fast chunks execute numerical FFNs but contribute zero full-model
 // observations. Every layer validates before the no-op journal merge.
 reset();
 OK(hipMemcpyAsync(global,initial.data(),bytes,hipMemcpyHostToDevice,stream));
 uint64_t quiet_intervals[]={64,0,64,0};
 OK(hipMemcpyAsync(ranges,quiet_intervals,sizeof(quiet_intervals),hipMemcpyHostToDevice,stream));
 OK(hipMemsetAsync(invalid,0,4,stream));
 ds41_validate_prefill_journal<<<1,256,0,stream>>>(local,stride,E,L,N,epochs,invalid,ranges);
 ds41_merge_prefill_journal<<<L,256,0,stream>>>(global,local,stride,E,invalid);
 OK(hipStreamSynchronize(stream));OK(hipMemcpy(&flag,invalid,4,hipMemcpyDeviceToHost));assert(flag==0);
 OK(hipMemcpy(read.data(),global,bytes,hipMemcpyDeviceToHost));assert(read==initial);
 // Even one accidental fast observation must reject the whole commit.
 uint64_t accidental=1;OK(hipMemcpyAsync(local,&accidental,8,hipMemcpyHostToDevice,stream));
 OK(hipMemsetAsync(invalid,0,4,stream));
 ds41_validate_prefill_journal<<<1,256,0,stream>>>(local,stride,E,L,N,epochs,invalid,ranges);
 ds41_merge_prefill_journal<<<L,256,0,stream>>>(global,local,stride,E,invalid);
 OK(hipStreamSynchronize(stream));OK(hipMemcpy(&flag,invalid,4,hipMemcpyDeviceToHost));assert(flag==1);
 OK(hipMemcpy(read.data(),global,bytes,hipMemcpyDeviceToHost));assert(read==initial);
 OK(hipFree(ranges));
 puts("PASS GPU prunedprefill interval manifest: suffix and zero-FFN layers accepted; falsecounts/outofchunk rejected");
 puts("PASS GPU tentativeprefill: partial/cancel nevererase interleaveddecode; wholechunk validation+merge exactusage/counters/sourceepoch/positions/activation/actual1or4or16precision; no FFNreplay");
 for(void*p:{static_cast<void*>(epochs),static_cast<void*>(local),static_cast<void*>(global),static_cast<void*>(input),static_cast<void*>(weight),static_cast<void*>(ids),static_cast<void*>(invalid),static_cast<void*>(formats)})OK(hipFree(p));OK(hipStreamDestroy(stream));
}
