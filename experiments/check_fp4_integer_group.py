"""CPU arithmetic check: four exact products followed by the native FP32 tree."""

import json
import torch

torch.set_num_threads(32)
torch.manual_seed(4950418)
count = 32768
codes = torch.randint(0, 256, (count, 32), dtype=torch.uint8)
codes[(codes & 127) == 127] = 0  # The native activation quantizer emits finite codes.
weights = torch.randint(0, 16, (count, 32), dtype=torch.int64)
codes[0].fill_(126)
weights[0].fill_(7)
codes[1].fill_(254)
weights[1].fill_(7)
codes[2].fill_(0)
weights[2].fill_(8)
codes[3].fill_(128)
weights[3].fill_(0)
q = codes.view(torch.float8_e4m3fn).float()
table = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])
w = table[weights]
products = q * w


def reduce(values, offsets):
    values = values.clone()
    for offset in offsets:
        previous = values.clone()
        values[:, : values.shape[1] - offset] += previous[:, offset:]
    return values[:, 0]


reference = reduce(products, (16, 8, 4, 2, 1))
iq = (q * 512).to(torch.int32)
iw = (w * 2).to(torch.int32)
mag = iq.abs()
sign = torch.where(iq < 0, -1, 1)
limbs = [((mag >> shift) & 127) * sign for shift in (0, 7, 14)]
assert torch.equal(limbs[0] + limbs[1] * 128 + limbs[2] * 16384, iq)
assert max(int(t.abs().max()) for t in limbs) <= 127
indices = torch.arange(8)[:, None] + torch.tensor([0, 16, 8, 24])[None, :]
partial = sum(
    (limb[:, indices] * iw[:, indices]).sum(-1, dtype=torch.int32) * factor
    for limb, factor in zip(limbs, (1, 128, 16384))
)
bound = 4 * 229376 * 12
assert bound < 2**24 and int(partial.abs().max()) <= bound
floating = partial.float() / 1024
# Integer zero has no sign; reproduce the four-term tree's negative zero.
terms = products[:, indices]
negative_zero = ((terms == 0) & torch.signbit(terms)).all(-1)
floating = torch.where(negative_zero, torch.full_like(floating, -0.0), floating)
candidate = reduce(floating, (4, 2, 1))
different = int((reference.view(torch.int32) != candidate.view(torch.int32)).sum())
assert different == 0
print(
    json.dumps(
        dict(
            status="PASS",
            groups=count,
            products=count * 32,
            maximum_four_product_integer=bound,
            fp32_exact_integer_limit=2**24,
            bitwise_group_differences=different,
            signed_zero_included=True,
            scope="CPU finite E4M3/E2M1 arithmetic regrouping only; not GPU dot4 correctness, timing, scaled-FMA or model qualification",
        ),
        indent=2,
    )
)
