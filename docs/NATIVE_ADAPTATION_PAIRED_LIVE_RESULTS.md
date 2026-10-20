# First live paired adaptive sequence assessment

2026-10-20, preserved native32b188f. After its durable16-position baseline and12-task answer screen, the same manually launched server completed40sampling requests plus2follow-ups, each96outputtokens. All42requests returned successfully. Median strict decode95forwards/decode_time was12.776TPS(range12.369–12.909) at short contexts. No64K throughput claim follows.

The worker captured2,629records with731bounded drops and completed24idle evaluator invocations. Seven unique experts passed local current/older held-out FFN evaluation and produced persisted proposals: layer0experts29,69,112,131,197,282 and layer1expert120. Current local NMSE fell approximately46–73%; local-results.json records exact pairs. Sidecars remain quality_approved=false. This does not mean seven full-model approvals.

One compact candidate reached owner publication and a full16-position paired assessment. A durable verdict requested rollback, and final owner metrics report rolled_back_updates=1,confirmed_updates=0,pending_update_id=0,retained_previous_bytes=0. The shared immutable reference ID matches before/after; the content/version roster fingerprint differs. This qualifies a real persisted verdict and owner rollback execution, not an independently rerun post-rollback full-logit equivalence check.

| Metric | Before | Candidate |
| --- | ---: | ---: |
| Mean KL |0.995298|0.986783|
| Reference-greedy token NLL |2.336639|2.290519|
| Mean total variation |0.270535|0.272199|
| Top1 agreement |11/16|11/16|

The result is mixed: meanKL/NLL improve, TV worsens, and per-case meanKL changes are arithmetic−0.0416341,code+0.000387744,factual0,instruction+0.00718815. The current policy has exactly zero meanKL,per-caseKL andmeanNLL allowances. It therefore rejects code/instruction regressions despite improved overallKL/NLL. No100% agreement with the official model is required. Nonzero allowances must be explicit and anchored against startup quality as well as the latest accepted result; otherwise repeated accepted small regressions could drift. That anchor is being implemented separately; defaults have not been silently relaxed.

The historical teacher contains one post-EOS position; the original16-position artifact/verdict is retained without relabeling. See NATIVE_REFERENCE_TOKEN_RANKS.md. Future source export stops atEOS. The practical12-task screen is separate; an official-checkpoint answer comparison remains pending.

## Idle publication defect and next fix

Local candidates initially waited for capacity while the optional FP4 tier was full. Actual retirement/capacity scheduling and ready-queue publication occur inside before_graph, so quiet idle serving cannot advance them. Two follow-up foreground requests progressed the first proposal; another proposal was queued later but not published before shutdown. This is a concrete missing part of fully autonomous idle adaptation. The next change is an inference-owner idle pump that processes retirement, capacity and ready publication without fake token steps, route counts or sample captures. A small actualGPUfixture is being used before another fullmodelrun.

The16GiB guard observed minimum25.856GiB available, sent no signals, and the server intentionally exited normally. All server/guard/campaign/follow-up sessions were reaped. No sampler failure, poisoned state, severe cancellation or baseline group loss was reported. The report does not establish concurrent streams, restart restoration,64Kperformance,or complete adaptive-runtime qualification.

Evidence: records/native-adaptive-quality-32b188f-{campaign.jsonl,followup.jsonl,local-results.json,final-metrics.json,guard.json}, records/owner-quality-32b188f/sequence-epoch-1-82104218193794.json and native-quality-32b188f-server.log. Matching immutable binary/libraries remain under ~/ds41-lucebox-serving/adaptive/build-quality-32b188f.
