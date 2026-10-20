#pragma once
#include "../common/step_graph.h"
#include "sequence_quality_allocation.h"
namespace luce::common {
inline void quality_step_graph_free(StepGraph &sg) {
  auto*budget=sequence_quality_allocation;
  const void*ctx=sg.ctx,*commit_ctx=sg.commit_ctx,*commit_buffer=sg.commit_buffer;
  // This operation retains allocator and both metadata backings/charges.
  step_graph_free(sg);
  if(budget){budget->release(ctx);budget->release(commit_ctx);budget->release(commit_buffer);}
}
inline void quality_step_graph_destroy(StepGraph &sg) {
  auto*budget=sequence_quality_allocation;
  const void*ctx=sg.ctx,*commit_ctx=sg.commit_ctx,*commit_buffer=sg.commit_buffer,*alloc=sg.alloc;
  // Context/captures must retire before external pinned metadata. Common
  // destroy then physically drops pinned backing and legacy vector capacity.
  step_graph_destroy(sg);
  {std::vector<uint8_t>retired;retired.swap(sg.meta_arena);}
  if(budget){budget->release(ctx);budget->release(commit_ctx);budget->release(commit_buffer);budget->release(alloc);budget->release(&sg.meta_arena);}
}
}
