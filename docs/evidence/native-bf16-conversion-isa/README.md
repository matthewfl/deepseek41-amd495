# Packed BF16 conversion ISA check

The installed LLVM22 assembler rejects `v_cvt_pk_bf16_f32 v0, v1, v2` for
gfx1151 with "instruction not supported on this GPU". The same syntax assembles
successfully for gfx950. This positive control distinguishes unavailable
instruction support from invalid assembly syntax. Exact commands, tool hash,
version and stderr are retained in receipt.json.

This closes replacing the current software BF16 rounding with that native
conversion on this device. No kernel was compiled or launched, and no default,
precision or production source was changed. It is not a universal proof that
the current software rounding sequence is optimal.

LLVM's [feature-change record](https://github.com/llvm/llvm-project/commit/62187a60e61017c3a453bb138d27f9bdda27879d)
provides additional primary-source context on BF16 conversion features on other
targets; it must not be used to enable another GPU's opcode on gfx1151.
