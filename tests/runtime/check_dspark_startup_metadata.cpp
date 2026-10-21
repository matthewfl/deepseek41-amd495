#include "deepseek4/dspark_startup_metadata.h"
#include "deepseek4/startup_workspace_plan.h"
#include "ggml-cpu.h"
#include <cassert>
#include <filesystem>
#include <unistd.h>
using namespace luce::common;
int main() {
    const auto path=std::filesystem::temp_directory_path()/
        ("ds41-startup-mtp-"+std::to_string(getpid())+".gguf");
    auto *ctx=ggml_init({1<<16,nullptr,false});assert(ctx);
    auto *weight=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,16,16);
    ggml_set_name(weight,"dflash.fc.weight");
    auto *g=gguf_init_empty();
    const std::string prefix="deepseek41-dflash-draft.";
    gguf_set_val_str(g,"general.architecture","deepseek41-dflash-draft");
    for (auto key: {"embedding_length","attention.sliding_window"})
        gguf_set_val_u32(g,(prefix+key).c_str(),16);
    gguf_set_val_u32(g,(prefix+"vocab_size").c_str(),32);
    gguf_set_val_u32(g,(prefix+"block_count").c_str(),2);
    gguf_set_val_u32(g,(prefix+"attention.key_length").c_str(),8);
    gguf_set_val_u32(g,(prefix+"dflash.n_target_layers").c_str(),2);
    const int32_t capture[]{0,1};
    gguf_set_arr_data(g,(prefix+"dflash.capture_layer_ids").c_str(),GGUF_TYPE_INT32,capture,2);
    gguf_add_tensor(g,weight);
    assert(gguf_write_to_file(g,path.c_str(),false));
    const auto inspected=inspect_dspark_startup_metadata(path,ggml_backend_cpu_buffer_type());
    assert(inspected.embedding==16&&inspected.vocabulary==32&&inspected.layers==2);
    assert(inspected.window==16&&inspected.block==5&&inspected.capture_layers==std::vector<int>({0,1}));
    const auto actual=ggml_nbytes(weight);
    assert(inspected.weight_bytes>=actual&&inspected.weight_bytes<actual+2*uint64_t(sysconf(_SC_PAGESIZE)));
    std::filesystem::resize_file(path,std::filesystem::file_size(path)-1);
    bool rejected=false;
    try {inspect_dspark_startup_metadata(path,ggml_backend_cpu_buffer_type());}
    catch (const std::invalid_argument &) {rejected=true;}
    assert(rejected);
    std::filesystem::remove(path);gguf_free(g);ggml_free(ctx);
}
