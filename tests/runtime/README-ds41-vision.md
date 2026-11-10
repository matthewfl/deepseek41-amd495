V4.1 vision CPU reference tests use `/usr/bin/python` with Pillow 13.0.0 and
NumPy 2.5.4 in the qualification environment. These are test dependencies only;
production preprocessing remains C++ and does not import Python/Pillow. The
checkpoint's own inference/requirements.txt does not pin Pillow. Pillow 13
changed two-pass bicubic ordering; the V4.1 entrypoint pins that ordering while
the legacy resize entrypoint retains its previous behavior.

Build `check_ds41_vision_preprocess.cpp` with deepseek4_vision_preprocess.cpp and
common/vision/image_resize.cpp (`-std=c++17 -O2 -Iruntime/src`), then run:

    /usr/bin/python tests/test_ds41_vision_reference.py --binary <check-preprocess>

`check_ds41_vision_geometry.cpp` performs allocation sizing only, no tensor
payload allocation or inference. `check_ds41_vision_encoder.cpp` loads only the
vision GGUF on HIP, exports actual-checkpoint stages and checks BF16/finite
boundaries; its first observed encode includes diagnostic exports, while its
second encode reports complete encode wall time without exports. This alone
is not an official-model numerical oracle; compare exported stages separately.
