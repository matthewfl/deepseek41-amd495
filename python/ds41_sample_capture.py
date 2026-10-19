"""Rare selected-vector copies at the routed expert boundary."""

import ctypes
import torch


def capture_inputs(bank, key, request_id, positions, epoch, inputs, routing, *, phase):
    if (
        inputs.dtype != torch.bfloat16
        or inputs.ndim != 2
        or routing.shape != (inputs.shape[0], 1)
        or len(positions) != inputs.shape[0]
    ):
        raise ValueError(
            "sample capture expects BF16 expert rows and matching metadata"
        )
    if not positions:
        return
    rows = bank.select_rows(
        key, request_id, positions[0], epoch, len(positions), phase=phase
    )
    for index in rows:
        position = positions[index]

        def produce(index=index):
            row = inputs[index].detach().to(device="cpu").contiguous()
            if not torch.isfinite(row).all():
                raise ValueError("nonfinite expert input")
            values = ctypes.string_at(row.data_ptr(), row.numel() * 2)
            return values, float(routing[index, 0].item())

        bank.offer(
            key,
            request_id,
            position,
            epoch,
            inputs.shape[1],
            produce,
            phase=phase,
            _selected=True,
        )
