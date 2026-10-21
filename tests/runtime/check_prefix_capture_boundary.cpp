#include "server/prefix_cache.h"
#include "gguf.h"
#include <cassert>
#include <unistd.h>
using namespace luce::common;
int main() {
    char path[] = "/tmp/ds41-prefix-boundary-XXXXXX";
    const int fd = mkstemp(path); assert(fd >= 0); close(fd);
    auto *metadata = gguf_init_empty();
    const char *words[] = {"a", "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>"};
    const int32_t types[] = {1, 3, 3, 3, 3};
    gguf_set_arr_str(metadata, "tokenizer.ggml.tokens", words, 5);
    gguf_set_arr_data(metadata, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types, 5);
    gguf_set_val_u32(metadata, "tokenizer.ggml.eos_token_id", 2);
    assert(gguf_write_to_file(metadata, path, true)); gguf_free(metadata);
    Tokenizer tokenizer; assert(tokenizer.load_from_gguf(path)); unlink(path);
    PrefixCache cache(2, tokenizer);
    assert(!cache.disabled());
    std::vector<int32_t> prompt(1024, 0);
    prompt[0] = 1; prompt[1] = 3; prompt.back() = 4;
    assert((find_all_boundaries(prompt, cache.chat_markers()) == std::vector<int>{2,1024}));
    {
        auto old = cache.reserve_inline_snap(prompt);
        assert(old.active() && old.target_cut() == 2);
    }
    auto capture = cache.reserve_inline_snap(prompt, 0, false, 0, -1,
        [](int){return size_t(1024);}, 6);
    assert(capture.active() && capture.target_cut() == 1024);
    const int slot = capture.slot();
    capture.commit(prompt, 1024);
    assert(cache.lookup(prompt) == std::make_pair(slot, 1024));
    // Forced/shared tiny head must also yield to the reachable terminal boundary.
    PrefixCache forced_cache(2, tokenizer);
    auto forced = forced_cache.reserve_inline_snap(prompt, 0, true, 2, -1, {}, 6);
    assert(forced.active() && forced.target_cut() == 1024);
}
