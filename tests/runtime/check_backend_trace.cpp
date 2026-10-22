#include "ggml-cuda/trace.h"
#include <cassert>
#include <cstring>
#include <string>
static std::string last_label;
static int pushes, pops;
extern "C" const char * ggml_op_name(enum ggml_op) { return "MUL_MAT"; }
extern "C" const char * ggml_type_name(enum ggml_type) { return "f32"; }
static int push(const char * label) { ++pushes; last_label = label; return 0; }
static int pop() { return ++pops; }
static int failed_push(const char *) { ++pushes; return -1; }
static int other_pop() { return 0; }
int main() {
    ggml_cuda_trace_state state;
    { ggml_cuda_trace_scope scope(state, nullptr, 0, 0, "eager"); }
    assert(pushes == 0 && pops == 0 && state.next_id.load() == 1);
    assert(!state.install({push, nullptr}));
    assert(state.install({push, pop}));
    assert(state.install({push, pop}));
    assert(!state.install({push, other_pop}));
    ggml_tensor src{}, node{};
    src.ne[0] = 128; src.ne[1] = 64; src.ne[2] = src.ne[3] = 1;
    node.ne[0] = 64; node.ne[1] = node.ne[2] = node.ne[3] = 1;
    node.src[0] = &src;
    std::strcpy(node.name, "layer.3.projection");
    for (int i = 0; i != 2; ++i) {
        ggml_cuda_trace_scope scope(state, &node, 1, 2, "eager", 7, &node);
        continue;
    }
    assert(pushes == 2 && pops == 2);
    assert(last_label.find("ggml.dispatch") != std::string::npos);
    assert(last_label.find("start_node=7") != std::string::npos);
    assert(last_label.find("name=layer.3.projection") != std::string::npos);
    assert(last_label.find("src0=f32[128,64,1,1]") != std::string::npos);
    assert(last_label.find("src1=") == std::string::npos);
    { ggml_cuda_trace_scope scope(state, &node, 1, 2, "replay"); }
    assert(pushes == 3 && pops == 3);
    assert(last_label.find("ggml.graph_launch") != std::string::npos);
    assert(last_label.find("mode=replay") != std::string::npos);
    assert(last_label.find("start_node=") == std::string::npos);
    ggml_cuda_trace_state failed_state;
    assert(failed_state.install({failed_push, pop}));
    { ggml_cuda_trace_scope scope(failed_state, nullptr, 0, 0, "eager"); }
    assert(pushes == 4 && pops == 3); // Failed pushes do not create a range.
}
