# Wave-specialized two-bank synchronization gate

The proposed compact expert pipeline dedicates four producer waves to the next tile while eight consumer waves process the current tile. Before running actual weight/matrix arithmetic, this small ownership test checks the **common-barrier** schedule with384 threads and exactly61440B of LDS. All threads encounter the same lexical barrier after each stage; producer/consumer roles do not use separate conditional barriers.

Two7680-word banks hold deterministic block/stage/index values. Producers fill the next bank while consumers sum the current bank. The stage barrier publishes new values and retires old reads before that bank is reused. One seed barrier plus160 stage barriers matches the planned schedule. All80 blocks,256 consumers per block and160 stages are checked against a CPU integer reference, for four complete replays:20480 full outputs each. GDB exited normally0; there is no timeout/deadlock and no mismatching output.

This is **not a performance measurement or proof of the FFN implementation**. It contains no quantized weights, decoder, WMMA or adaptive routes. Its resource result (14VGPR,61440B LDS,private0) applies only to this synchronization test. The actual FFN probe has its own resource and numerical gates.

Source: `bench/check_wave_pipeline_sync.cpp`. Build used `/opt/rocm/bin/hipcc -O3 --offload-arch=gfx1151 -std=c++20`; build session7532 and subsequent serialized GDB execution both completed0. Both used the shared GPU lock. No runtime source, activation precision, power policy or server configuration changed.
