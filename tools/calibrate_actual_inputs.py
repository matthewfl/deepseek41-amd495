"""Bounded real-input calibration audit; never changes serving precision."""

import argparse
import json
from pathlib import Path
import tempfile
import time
import torch
from ds41_artifacts import SidecarStore
from ds41_calibration import ExpertCalibration
from ds41_calibration_policy import CalibrationLimits
from ds41_expert_versions import ExpertVersion
from ds41_model import TargetRuntime
from ds41_quantization_service import QuantizationService
from ds41_samples import SampleBank

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--catalog", required=True)
p.add_argument("--collect-seconds", type=int, default=240)
a = p.parse_args()
if not 1 <= a.collect_seconds <= 480:
    raise ValueError("collection budget must be 1..480 seconds")


class FocusBank(SampleBank):
    focus = None

    def select_rows(self, key, *args, **kwargs):
        if self.focus is not None and key != self.focus:
            return range(0, 0)
        return super().select_rows(key, *args, **kwargs)


subjects = [
    "rainbows",
    "ocean tides",
    "photosynthesis",
    "computer memory",
    "prime numbers",
    "volcanoes",
    "binary search",
    "bird migration",
    "electric motors",
    "weather forecasts",
    "vaccines",
    "probability",
    "solar panels",
    "DNA replication",
    "compilers",
    "ocean currents",
    "black holes",
    "radio waves",
    "sorting algorithms",
    "plant roots",
    "the water cycle",
    "batteries",
    "tectonic plates",
    "computer networks",
    "fractions",
    "animal camouflage",
    "sound waves",
    "recycling",
    "gravity",
    "database indexes",
    "coral reefs",
    "magnetic fields",
    "semiconductors",
    "cloud formation",
    "logic puzzles",
    "light refraction",
    "renewable energy",
    "machine learning",
    "musical harmony",
    "bridges",
    "insect navigation",
    "encryption",
    "fermentation",
    "city planning",
    "satellite orbits",
    "protein folding",
    "robot sensors",
    "sand dunes",
]
forms = [
    "Explain the basic mechanism behind {} in simple language.",
    "Give two useful facts about {} and describe why they matter.",
    "How does {} work, and what is a common misconception?",
    "Describe a practical example of {} for a curious student.",
]
bank = FocusBank(budget_bytes=256 << 20, per_stratum=32, sample_every=1)
limits = CalibrationLimits()
request_ids = {
    split: [str(i) for i in range(10000) if bank.request_identity(str(i))[1] == split]
    for split in ("training", "validation")
}
runtime = service = None
try:
    with tempfile.TemporaryDirectory(
        dir=Path(__file__).resolve().parents[1] / "cache"
    ) as root:
        runtime = TargetRuntime(
            a.catalog,
            max_context=128,
            expert_budget=64 << 30,
            sidecars=SidecarStore(root),
            sample_bank=bank,
        )
        started = time.monotonic()
        prompts = tokens = 0
        focus = None
        for index, subject in enumerate(subjects):
            if time.monotonic() - started >= a.collect_seconds:
                break
            runtime.reset()
            split = "training" if index % 2 == 0 else "validation"
            runtime._contexts.contexts[0].request_id = request_ids[split][index // 2]
            prompt = forms[index % len(forms)].format(subject)
            ids = torch.tensor(
                [runtime.tokenizer.encode(prompt, add_special_tokens=True)],
                device="cuda",
            )
            runtime.forward(ids)
            prompts += 1
            tokens += ids.shape[1]
            if focus is None and prompts >= 8:
                choices = []
                for key in {s.expert for s in bank.slots.values() if s.expert[1] >= 8}:
                    train, valid = bank.samples(key, "training"), bank.samples(
                        key, "validation"
                    )
                    if train and valid:
                        score = min(len(train), len(valid))
                        groups = min(
                            len({s.request_hash for s in train}),
                            len({s.request_hash for s in valid}),
                        )
                        choices.append((groups, score, len(train) + len(valid), key))
                if choices:
                    focus = max(choices)[-1]
                    bank.focus = focus
            if (
                focus is not None
                and limits.coverage(
                    focus,
                    bank.samples(focus, "training"),
                    bank.samples(focus, "validation"),
                )
                is None
            ):
                break
        collected = time.monotonic() - started
        report = None
        if focus is not None:
            service = QuantizationService(runtime.checkpoint, root)
            baseline = service.request(focus).result(30)
            calibration = ExpertCalibration(runtime.pool, service, bank, limits=limits)
            if calibration.begin(
                ExpertVersion(focus, baseline.key, baseline.record_id)
            ):
                deadline = time.monotonic() + 120
                while calibration.job is not None:
                    assert time.monotonic() < deadline
                    progress = calibration.step()
                    if progress.get("phase") == "quantizing":
                        time.sleep(0.005)
            report = calibration.last_report
        assert runtime.precision_manifest.snapshot().epoch == 0
        print(
            json.dumps(
                dict(
                    status="PASS",
                    prompts=prompts,
                    input_tokens=tokens,
                    collection_seconds=collected,
                    focused_expert=focus,
                    sample_stats=bank.stats(),
                    calibration=report,
                    serving_precision_epoch=0,
                    scope="Actual native model inputs from public audit prompts, held-out local calibration only; PASS covers audit execution and unchanged precision, not approved model quality or throughput",
                ),
                indent=2,
            )
        )
finally:
    if service is not None:
        service.close()
    if runtime is not None:
        runtime.close()
