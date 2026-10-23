#include "ggml-cuda/pool-two-region.h"
#include <cassert>
#include <limits>
#include <memory_resource>
#include <vector>
using Plan=ggml_cuda_two_region_plan;
template<class E,class F>void throws(F f){bool yes=false;try{f();}catch(const E&){yes=true;}assert(yes);}
struct FailingResource:std::pmr::memory_resource {
 bool fail=true;
 void *do_allocate(size_t n,size_t a) override {if(fail)throw std::bad_alloc();return std::pmr::new_delete_resource()->allocate(n,a);}
 void do_deallocate(void*p,size_t n,size_t a) override {std::pmr::new_delete_resource()->deallocate(p,n,a);}
 bool do_is_equal(const std::pmr::memory_resource&r)const noexcept override{return &r==this;}
};
int main(){
 const size_t c=ggml_cuda_pool_cold_charge(4096);Plan p(12*c);p.begin_graph(8*c,4*c);
 auto r=p.allocate(4096,Plan::lifetime::retained);assert(r.offset==8*c);
 auto a=p.allocate(4096,Plan::lifetime::transient),b=p.allocate(4096,Plan::lifetime::transient);assert(a.offset==0&&b.offset==c);
 p.release(a.offset,a.bytes);auto d=p.allocate(4096,Plan::lifetime::transient);assert(d.offset==2*c); // no reset while b alive
 throws<std::logic_error>([&]{p.begin_graph(8*c,4*c);});
 throws<std::logic_error>([&]{p.release(b.offset,b.bytes+1);});
 p.release(b.offset,b.bytes);p.release(d.offset,d.bytes);auto again=p.allocate(4096,Plan::lifetime::transient);assert(again.offset==0);p.release(again.offset,again.bytes);
 p.release(r.offset,r.bytes);auto next=p.allocate(4096,Plan::lifetime::retained);assert(next.offset==9*c);p.release(next.offset,next.bytes);
 throws<std::logic_error>([&]{p.release(next.offset,next.bytes);});
 p.begin_graph(c,c);auto rr=p.allocate(4096,Plan::lifetime::retained);assert(rr.offset==c);p.release(rr.offset,rr.bytes);
 auto x=p.allocate(4096,Plan::lifetime::transient);throws<std::bad_alloc>([&]{p.allocate(1,Plan::lifetime::transient);});p.release(x.offset,x.bytes);
 throws<std::bad_alloc>([&]{p.begin_graph(12*c,c);});throws<std::bad_alloc>([&]{p.allocate(SIZE_MAX,Plan::lifetime::transient);});throws<std::bad_alloc>([&]{p.allocate(0,Plan::lifetime::transient);});
 p.begin_graph(0,0);assert(p.empty());throws<std::bad_alloc>([&]{p.allocate(1,Plan::lifetime::retained);});
 throws<std::invalid_argument>([&]{p.begin_graph(1,4096);});
 FailingResource resource;Plan transactional(4*c,&resource);transactional.begin_graph(4*c,0);
 throws<std::bad_alloc>([&]{transactional.allocate(4096,Plan::lifetime::transient);});assert(transactional.empty());
 resource.fail=false;auto z=transactional.allocate(4096,Plan::lifetime::transient);assert(z.offset==0);transactional.release(z.offset,z.bytes);
 Plan big(SIZE_MAX);throws<std::bad_alloc>([&]{big.begin_graph(SIZE_MAX,1);});
 // Adversarial free order must not reset/reuse storage beneath a live owner.
 for(int n=1;n<=16;n++){Plan v(32*c);v.begin_graph(16*c,16*c);std::vector<Plan::allocation>t,m;
  for(int i=0;i<n;i++){t.push_back(v.allocate(4096,Plan::lifetime::transient));m.push_back(v.allocate(4096,Plan::lifetime::retained));}
  for(int i=n-1;i>=0;i--){v.release(t[i].offset,t[i].bytes);if(i)assert(v.active_count()==size_t(n+i));}
  for(auto z:m) { v.release(z.offset,z.bytes); }
  assert(v.empty());v.begin_graph(16*c,16*c);auto first=v.allocate(4096,Plan::lifetime::retained);assert(first.offset==16*c);v.release(first.offset,first.bytes);
 }
 // Exact nested lifetime that defeated a plain bump arena in grouped MXFP8:
 // one packed F32 matrix survives eight serial BF16 conversion/GEMM calls.
 // The producer prices their live peak, not eight accumulated dead groups.
 {constexpr size_t MiB=1u<<20;
  const size_t graph_t=ggml_cuda_pool_cold_charge(80*MiB)+ggml_cuda_pool_cold_charge(10*MiB)+ggml_cuda_pool_cold_charge(256*MiB);
  Plan nested(graph_t);nested.begin_graph(graph_t,0);
  const auto outer=nested.allocate(64*MiB,Plan::lifetime::transient);
  size_t first=0;
  for(int group=0;group<8;group++) {
   auto w=nested.allocate(8*MiB,Plan::lifetime::transient);
   auto x=nested.allocate(32*MiB,Plan::lifetime::transient);
   auto y=nested.allocate(8*MiB,Plan::lifetime::transient);
   if(!group)first=w.offset;else assert(w.offset==first);
   nested.release(y.offset,y.bytes);nested.release(x.offset,x.bytes);nested.release(w.offset,w.bytes);
   assert(nested.snapshot().transient_bump==outer.bytes);
  }
  nested.release(outer.offset,outer.bytes);assert(nested.empty());
 }

}
