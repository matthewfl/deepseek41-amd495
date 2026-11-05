#pragma once
// BENCH ONLY: real bounded native/mapped owners, not a production pool policy.
#include "common.cuh"
#include "ggml-backend-impl.h"
#include "common/mandatory_workspace_bank.h"
#include <sys/mman.h>
#include <array>
#include <stdexcept>
using QBBank=luce::common::MandatoryWorkspaceBank;
struct QBFixedPool final:ggml_cuda_pool{
 std::shared_ptr<QBBank> bank;QBBank::Ticket ticket;void*base=nullptr;size_t capacity,cursor=0,live=0;bool mapped;
 struct Span{void*ptr;size_t bytes;};std::array<Span,16>first{};size_t recorded=0;
 QBFixedPool(std::shared_ptr<QBBank>b,bool host,size_t n):bank(std::move(b)),capacity(n),mapped(host){
  ticket=bank->try_acquire(n,QBBank::Domain::Foreground);if(!ticket)throw std::bad_alloc();
  auto status=host?hipHostMalloc(&base,n,hipHostMallocNonCoherent):hipMalloc(&base,n);if(status!=hipSuccess)throw std::bad_alloc();
  if(host){void*d=nullptr;if(hipHostGetDevicePointer(&d,base,0)!=hipSuccess||d!=base||mlock(base,n)!=0){hipHostFree(base);base=nullptr;throw std::runtime_error("mapped pool same-VA/mlock failed");}}
  ticket.mark_materialized();
 }
 ~QBFixedPool()override{if(base){assert(live==0);assert(hipDeviceSynchronize()==hipSuccess);auto e=mapped?hipHostFree(base):hipFree(base);assert(e==hipSuccess);bank->retire_after_physical_free(std::move(ticket),false);}}
 void*alloc(size_t n,size_t*actual)override{size_t charge=(n+255)&~size_t(255);if(charge>capacity-cursor)throw std::bad_alloc();void*p=static_cast<char*>(base)+cursor;cursor+=charge;++live;*actual=charge;if(recorded<first.size())first[recorded++]={p,n};return p;}
 void free(void*p,size_t)override{assert(p>=base&&static_cast<char*>(p)<static_cast<char*>(base)+capacity&&live);if(!--live)cursor=0;}
 bool is_legacy()const override{return false;}size_t trim()override{return 0;}bool local_stream0_only()const override{return true;}
};
