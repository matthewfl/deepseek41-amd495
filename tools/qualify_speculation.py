#!/usr/bin/env python3
"""Qualify existing DSpark width and reference-QAT settings at 64K.

Runs one bounded trial under gdb and the shared GPU lock. No service is installed.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
import os
import re
from pathlib import Path
import signal
import socket
import subprocess
import time

from draft_capture_stream import DraftCaptureStream
from qualification_suite import DIVERSE_64K, SUITE_OUTPUT_TOKENS, SUITE_LABELS, fit_exact_suite_prompt, aggregate_suite, suite_definition, suite_target_flags
from benchmark import deadline, fit_prompt, post, read_stream, require_speculation, summarize
from gpu_lock import exclusive_gpu
from perf_cpu_profile import CpuPerfRecorder, cpu_profile_policy, profile_cached_request
from qualify_vocab import get_json, native_child, sha256
from server import ROOT, ServerConfig



def headline_eligible(args):
    return (not args.perf_cpu and not args.profile_sdk and not args.freeze_experts
            and args.minimum_probability_ratio == 1.0 and not args.acceptance_audit
            and not args.capture_decode_drafts)


def qualification_target_met(args, decode_met, prefill_met):
    return headline_eligible(args) and decode_met and prefill_met


def decode_draft_stream(root, phase, provenance):
    if phase not in ('cold', 'continued'):
        raise ValueError('invalid decode capture phase')
    return DraftCaptureStream(root/'live', root/phase, provenance={**provenance,
        'request_phase': phase, 'request_label': phase+'64k',
        'scope': 'instrumented diagnostic only', 'headline_eligible': False},
        max_step_tokens=5, parent_pid=os.getpid())


def eager_replay_summaries(log):
    """Only complete terminal counter snapshots count as replay evidence."""
    required = ('captures', 'replays', 'warmups', 'evictions', 'key_misses',
                'fallbacks', 'scope_eligible', 'graph_nodes')
    summaries = []
    for line in log.splitlines():
        if not line.startswith('[cuda-eager-replay-summary] '):
            continue
        fields = dict(re.findall(r'(\w+)=([^\s]+)', line))
        if not all(fields.get(k, '').isdigit() for k in required):
            continue
        row = {k: int(fields[k]) for k in required}
        # New resource/reason counters are optional for older native builds.
        for key, value in fields.items():
            if key.startswith(('hip_nodes_', 'live_execs_', 'signature_', 'evicted_')) and value.isdigit():
                row[key] = int(value)
        for key in ('last_fallback', 'last_eviction'):
            if key in fields:
                row[key] = fields[key][:128]
        summaries.append(row)
    return summaries



def request_replay_snapshots(log):
    """Cumulative owner snapshots, with validated adjacent deltas, never phase guesses."""
    counters = ('captures','replays','warmups','evictions','key_misses','fallbacks','scope_eligible',
        'evicted_signatures_lru','evicted_execs_lru','evicted_signatures_range','evicted_execs_range',
        'evicted_signatures_arena','evicted_execs_arena','evicted_signatures_provider',
        'evicted_execs_provider','evicted_signatures_other','evicted_execs_other')
    summaries = {}; rows = []; errors = []; previous = None; seen = set()
    for line in log.splitlines():
        if line.startswith('[ds4-spec-summary] '):
            fields = dict(re.findall(r'(\w+)=([^\s]+)',line))
            request = fields.get('request')
            if request in summaries: errors.append('duplicate native summary request '+str(request))
            summaries[request] = fields
        if not line.startswith('[ds4-spec-replay] '): continue
        fields = dict(re.findall(r'(\w+)=([^\s]+)',line)); request = fields.get('request')
        if not request or not request.isdigit() or fields.get('available') not in ('0','1'):
            errors.append('malformed replay snapshot'); continue
        if request in seen: errors.append('duplicate replay snapshot request '+request)
        seen.add(request)
        if request not in summaries: errors.append('snapshot without preceding exact native request '+request)
        row = {'request':int(request),'available':fields['available']=='1',
               'native_summary':summaries.get(request), 'delta_from_previous_snapshot':None}
        if row['available']:
            if not all(fields.get(k,'').isdigit() for k in counters):
                errors.append('incomplete replay counters request '+request);rows.append(row);previous=None;continue
            row.update({k:int(v) for k,v in fields.items() if v.isdigit() and k not in ('request','available')})
            row.update({k:fields[k][:128] for k in ('last_fallback','last_eviction') if k in fields})
            if previous is not None:
                if any(row[k]<previous[k] for k in counters):
                    errors.append('nonmonotonic counters/backend restart before request '+request)
                else:
                    row['delta_from_previous_snapshot']={k:row[k]-previous[k] for k in counters}
                    row['previous_request']=previous['request']
            previous=row
        else: previous=None
        rows.append(row)
    return {'scope':'cumulative backend snapshots; deltas include intervening work, no inferred phase',
            'valid':not errors,'errors':errors,'snapshots':rows}


def draft_block_profile_supported(spec_width, adaptive_width, confidence_width, ratio, requested=0):
    return ratio == 1.0 and (
        (spec_width == 3 and adaptive_width == confidence_width) or
        (spec_width == 4 and requested == 3 and adaptive_width == confidence_width))


def draft_block_evidence(log, requested, expected_q_cap=3):
    """Parse complete config/terminal rows; a flag alone is not execution."""
    rows = {}
    for tag, fields in [('config', ('requested','checkpoint','effective','q_cap','qualified','immutable_weights')),
                        ('summary', ('checkpoint','effective','q_cap','forwards'))]:
        prefix = '[ds4-draft-block' + ('] ' if tag == 'config' else '-summary] ')
        rows[tag] = []
        for line in log.splitlines():
            if not line.startswith(prefix):
                continue
            values = dict(re.findall(r'(\w+)=([^\s]+)', line))
            if all(values.get(k, '').isdigit() for k in fields):
                rows[tag].append({k:int(values[k]) for k in fields})
    configured = bool(requested and rows['config']) and all(
        r['requested']==requested and r['checkpoint']==5 and r['effective']==requested and
        r['q_cap']==expected_q_cap and r['qualified']==1 and r['immutable_weights']==1 for r in rows['config'])
    executed = bool(configured and rows['summary']) and all(
        r['checkpoint']==5 and r['effective']==requested and r['q_cap']==expected_q_cap for r in rows['summary']) and any(
        r['forwards']>0 for r in rows['summary'])
    return {'config':rows['config'], 'summary':rows['summary'], 'configured':configured,
            'executed':executed, 'requested_but_not_executed':bool(requested and not executed)}


def profile_settings(mode, sdk, decode_only=False):
    if mode not in ('system', 'kernels'):
        raise ValueError('unknown profile mode')
    if mode == 'kernels' and sdk is None:
        raise ValueError('--profile-mode kernels requires --profile-sdk')
    if decode_only and (sdk is None or mode != 'kernels'):
        raise ValueError('--profile-decode-only requires --profile-sdk and --profile-mode kernels')
    return {'roctx': sdk is not None and mode == 'system',
            'trace_flag': '--kernel-trace' if mode == 'kernels' else '--sys-trace'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'config/local.toml')
    parser.add_argument('--mode', choices=['exact','binary'], default='exact')
    parser.add_argument('--spec-width', type=int, choices=[2,3,4,5], required=True)
    parser.add_argument('--draft-block-size', type=int, choices=[0,2,3,4,5], default=0,
                        help='experimental proposal block; 0 keeps checkpoint geometry')
    parser.add_argument('--adaptive-width', type=int, choices=[0,1], default=1)
    parser.add_argument('--confidence-width', type=int, choices=[0,1], default=1)
    parser.add_argument('--batched-vocab', type=int, choices=[0,1], default=0,
                        help='exact shared packed-weight scans for independent target q2/q3 columns')
    parser.add_argument('--static-norm-mirrors', type=int, choices=[0,1], default=0,
                        help='exact immutable BF16 norm weight mirrors in admitted F32 storage')
    parser.add_argument('--shared-paged-maps', type=int, choices=[0,1], default=0,
                        help='within-round immutable map sharing for local speculative verification')
    parser.add_argument('--engram-seed-read-ahead', type=int, choices=[0,1], default=0,
                        help='overlap exact known-token Engram reads with MTP drafting')
    parser.add_argument('--reserve-native-replacement', type=int, choices=[0,1], default=0,
                        help='replace native expert overlays within a victim-funded physical ceiling')
    parser.add_argument('--normalize-route-frequency', type=int, choices=[0,1], default=0,
                        help='rank experts by per-layer observed route shares across unequal cohort sizes')
    parser.add_argument('--map-buckets', type=int, choices=[0,1], default=0,
                        help='exact padded history maps for verifier topology reuse')
    parser.add_argument('--paged-attention-head-groups', type=int, choices=[0,1,2,4], default=0,
                        help='paged attention scheduling override; 0 inherits the global setting')
    parser.add_argument('--paged-attention-splits', type=int, choices=[1,4,5], default=1,
                        help='experimental paged WMMA key partitions; 1 keeps the reference path')
    parser.add_argument('--direct-paged-indexer', type=int, choices=[0,1], default=0,
                        help='exact direct F16 reads for certified canonical indexer pages')
    parser.add_argument('--draft-vocab-candidates', type=int, choices=[0,1024,4096], default=0,
                        help='opt-in approximate draft shortlist; target verification stays strict')
    parser.add_argument('--admitted-arena', type=int, choices=[0,1], default=0,
                        help='experimental scratch arena within the existing admitted pool budget')
    parser.add_argument('--eager-replay', type=int, choices=[0,1], default=0,
                        help='experimental resident-only HIP replay; requires admitted arena')
    parser.add_argument('--fused-router', type=int, choices=[0,1], default=0,
                        help='existing fused DS4 expert selection and route weights')
    parser.add_argument('--hip-wait-mode', choices=['default','blocking'], default='default',
                        help='private HIP completion-wait diagnostic; requires explicit HIP target')
    parser.add_argument('--reference-qat', type=int, choices=[0,1], default=0)
    parser.add_argument('--reference-linear', type=int, choices=[0,1], default=0)
    parser.add_argument('--input-rms', type=int, choices=[0,1], default=1)
    parser.add_argument('--minimum-probability-ratio', type=float, default=1.0)
    parser.add_argument('--freeze-experts', action='store_true', help='disable expert promotions; verify zero version publications in the report')
    parser.add_argument('--acceptance-audit', action='store_true', help='full-logit mismatch ranks; includes readback overhead')
    parser.add_argument('--candidates', type=int, default=16384)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8146)
    parser.add_argument('--prompt-file', type=Path)
    parser.add_argument('--suite', choices=['diverse64k'], help='four fixed distinct exact64K contexts,256 outputs each; aggregate decode gate')
    parser.add_argument('--profile-sdk', type=Path, help='rocprof SDK root; diagnostic trace, not headline timing')
    parser.add_argument('--profile-decode-only', action='store_true',
                        help='SDK kernel trace only inside 64K DSpark decode steps; excludes warmup/prefill')
    parser.add_argument('--perf-cpu', action='store_true',
                        help='diagnostic cpu-clock perf sampling; excludes headline qualification')
    parser.add_argument('--perf-cpu-after-timing', action='store_true',
                        help='attach CPU perf after timing/metrics; profile one extra cached request only')
    parser.add_argument('--profile-mode', choices=['system','kernels'], default='system',
                        help='kernel-only tracing disables ROCTX and HIP API capture')
    parser.add_argument('--decode-target', type=float, default=15.0)
    parser.add_argument('--prefill-target', type=float, default=0.0)
    parser.add_argument('--capture-indexer', type=Path, help='opt-in post-benchmark diagnostic capture')
    parser.add_argument('--capture-ffn-routes', type=Path,
                        help='one untimed post-benchmark capture of typed expert routes')
    parser.add_argument('--capture-ffn-routes-count', type=int, default=1,
                        help='1..16 untimed route captures using the same loaded server')
    capture_modes=parser.add_mutually_exclusive_group()
    capture_modes.add_argument('--capture-draft', type=Path, help='arm one real-input draft capture after timed requests')
    capture_modes.add_argument('--capture-decode-drafts', type=Path,
                               help='diagnostic-only actual cold/continued round captures; disables headline qualification')
    parser.add_argument('--capture-draft-count', type=int, default=1,
                        help='capture 1..64 short continued requests with one model load')
    parser.add_argument('--capture-after-deltas', type=int, default=0,
                        help='delay diagnostic capture until this many streamed content deltas')
    args = parser.parse_args()
    if not 1 <= args.capture_ffn_routes_count <= 16:
        parser.error('capture-ffn-routes-count must be in 1..16')
    if args.capture_ffn_routes_count != 1 and not args.capture_ffn_routes:
        parser.error('multiple route captures require --capture-ffn-routes')
    try:
        profiling = profile_settings(args.profile_mode, args.profile_sdk, args.profile_decode_only)
        cpu_policy = cpu_profile_policy(args.perf_cpu, args.perf_cpu_after_timing, args.profile_sdk)
    except ValueError as error:
        parser.error(str(error))
    if not 1 <= args.capture_draft_count <= 64:
        parser.error('capture-draft-count must be in 1..64')
    if args.capture_draft_count > 1 and (not args.capture_draft or args.capture_after_deltas != 0):
        parser.error('multiple draft captures require --capture-draft and --capture-after-deltas 0')
    if not 0 <= args.capture_after_deltas <= 128:
        parser.error('capture-after-deltas must be in 0..128')
    if not 512 <= args.candidates <= 16384:
        parser.error('candidates must be in 512..16384')
    if not math.isfinite(args.decode_target) or args.decode_target <= 0:
        parser.error('decode-target must be finite and positive')
    if not math.isfinite(args.prefill_target) or args.prefill_target < 0:
        parser.error('prefill-target must be finite and nonnegative')
    if args.eager_replay and not args.admitted_arena:
        parser.error('--eager-replay requires --admitted-arena 1')
    if args.draft_block_size and not draft_block_profile_supported(
            args.spec_width, args.adaptive_width, args.confidence_width,
            args.minimum_probability_ratio, args.draft_block_size):
        parser.error('--draft-block-size requires strict ratio1 and width3 with paired adaptive/confidence, or block3/width4 with adaptive/confidence both off or both on')
    if args.suite and args.prompt_file:
        parser.error('--suite uses fixed documented corpora; --prompt-file is incompatible')
    if args.suite and (args.profile_sdk or args.perf_cpu or args.perf_cpu_after_timing
            or args.capture_decode_drafts or args.capture_draft or args.capture_ffn_routes or args.capture_indexer):
        parser.error('--suite is a bounded uninstrumented workload; profiling/capture options are incompatible')
    out = args.output.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out/'provenance.json').exists():
        parser.error('refusing to overwrite a previous trial')
    binary = (ROOT/'build/server/ds41-server').resolve()
    config = replace(ServerConfig.read(args.config), host='127.0.0.1', port=args.port,
                     context=73728, chunk=8192, threads=32, concurrency=2,
                     mtp=True, speculation_min_probability_ratio=args.minimum_probability_ratio, vocab_lookup='binary', indexer_lookup=args.mode,
                     indexer_candidates=args.candidates)
    config = config.prepared(binary.parent/'ds41-checkpoint-converter')
    config.check_inputs(binary)
    with socket.socket() as probe:
        if probe.connect_ex((config.host, config.port)) == 0:
            parser.error('benchmark port is occupied')
    if not 0 < args.minimum_probability_ratio <= 1:
        parser.error('minimum-probability-ratio must be in (0,1]')
    env = config.environment(dict(os.environ), profile=profiling['roctx'])
    if args.freeze_experts:
        env['LUCE_DS41_AUTOPROMOTE'] = '0'
    if args.acceptance_audit:
        env['LUCE_DS41_SPEC_ACCEPT_AUDIT'] = '1'
    if args.capture_draft:
        draft_capture = args.capture_draft.expanduser().resolve()
        draft_capture.mkdir(parents=True, exist_ok=True)
        if any((draft_capture / name).exists() for name in ('arm', 'claimed', 'metadata.json')):
            parser.error('draft capture directory has already been used')
        env['LUCE_DS41_DRAFT_CAPTURE_DIR'] = str(draft_capture)
    decode_capture = args.capture_decode_drafts.expanduser().resolve() if args.capture_decode_drafts else None
    if decode_capture:
        for phase in ('live', 'cold', 'continued'):
            directory=decode_capture/phase
            directory.mkdir(parents=True, exist_ok=True)
            if any(directory.iterdir()):
                parser.error('decode draft capture directories must be empty')
        env['LUCE_DS41_DRAFT_CAPTURE_DIR']=str(decode_capture/'live')
        env['LUCE_DS4_TOKEN_TRACE']='1'
    # Apply private qualification flags after production environment sanitization.
    env.update(LUCE_DS4_SPEC_Q=str(args.spec_width),
               LUCE_DS4_ADAPTIVE_WIDTH=str(args.adaptive_width),
               LUCE_DS4_CONFIDENCE_WIDTH=str(args.confidence_width),
               LUCE_DS41_PAGED_MAP_BUCKETS=str(args.map_buckets),
               LUCE_DS41_SHARE_PAGED_MAP_INPUTS=str(args.shared_paged_maps),
               LUCE_DS41_STATIC_NORM_MIRRORS=str(args.static_norm_mirrors),
               LUCE_DS41_BATCHED_VOCAB=str(args.batched_vocab),
               LUCE_DS41_ENGRAM_SEED_READ_AHEAD=str(args.engram_seed_read_ahead),
               LUCE_DS41_RESERVE_NATIVE_REPLACEMENT=str(args.reserve_native_replacement),
               LUCE_DS41_NORMALIZE_ROUTE_FREQUENCY=str(args.normalize_route_frequency),
               LUCE_DS41_DRAFT_BLOCK_SIZE=str(args.draft_block_size),
               LUCE_DS41_INDEXER_DIRECT_PAGED_B=str(args.direct_paged_indexer),
               GGML_CUDA_MLA_STREAM_WMMA_SPLITS=str(args.paged_attention_splits),
               LUCE_DS41_DRAFT_VOCAB_CANDIDATES=str(args.draft_vocab_candidates),
               GGML_CUDA_EAGER_POOL_ARENA=str(args.admitted_arena),
               GGML_CUDA_EAGER_REPLAY=str(args.eager_replay),
               LUCE_DS4_FUSE_ROUTER=str(args.fused_router),
               LUCE_DS41_HIP_BLOCKING_WAIT='1' if args.hip_wait_mode == 'blocking' else '0',
               LUCE_DS41_DSPARK_REFERENCE_QAT=str(args.reference_qat),
               LUCE_DS41_DSPARK_REFERENCE_LINEAR=str(args.reference_linear),
               LUCE_DS41_DSPARK_INPUT_RMS=str(args.input_rms))
    if args.paged_attention_head_groups:
        env['GGML_CUDA_MLA_PAGED_WMMA_HEAD_GROUPS'] = str(args.paged_attention_head_groups)
    else:
        env.pop('GGML_CUDA_MLA_PAGED_WMMA_HEAD_GROUPS', None)
    if args.capture_indexer:
        capture = args.capture_indexer.expanduser().resolve()
        capture.mkdir(parents=True, exist_ok=True)
        if (capture/'arm').exists():
            parser.error('capture directory is already armed')
        env['LUCE_DS41_INDEXER_CAPTURE_DIR'] = str(capture)
    if args.capture_ffn_routes:
        route_capture = args.capture_ffn_routes.expanduser().resolve()
        route_capture.mkdir(parents=True, exist_ok=True)
        if any(route_capture.iterdir()):
            parser.error('FFN route capture directory has already been used')
        env['LUCE_DS41_FFN_ROUTE_CAPTURE_DIR'] = str(route_capture)
    if args.profile_decode_only:
        env['LUCE_DS41_PROFILE_DECODE_ONLY'] = '1'
    application = config.command(binary)
    if args.profile_sdk:
        sdk = args.profile_sdk.expanduser().resolve()
        if not (sdk/'bin/rocprofv3').is_file(): parser.error('missing profile-sdk/bin/rocprofv3')
        env['LD_LIBRARY_PATH'] = '/opt/rocm/lib'
        application = ['/usr/bin/python3',str(sdk/'bin/rocprofv3'),'--rocm-root',str(sdk),
            profiling['trace_flag'],*(['--marker-trace','true','--selected-regions','true'] if args.profile_decode_only else []),'--disable-signal-handlers','true','--output-format','csv','--output-directory',str(out/'profile'),
            '--output-file','server','--'] + application
    command = ['gdb','--batch','--return-child-result',
               '-ex','set pagination off','-ex','set auto-solib-add off',
               '-ex','set debuginfod enabled off',
               '-ex','handle SIGPIPE nostop noprint pass',
               '-ex','handle SIGTERM nostop noprint pass',
               '-ex','run','-ex','thread apply all bt','--args'] + application
    libs = binary.parent/'runtime/deps/llama.cpp/ggml/src'
    hashed = [binary, libs/'libggml-base.so', libs/'libggml.so', libs/'ggml-hip/libggml-hip.so']
    record = {'started_utc':datetime.now(timezone.utc).isoformat(), 'mode':args.mode,
              'spec_width_cap':args.spec_width, 'adaptive_width':args.adaptive_width,
              'draft_block_size':args.draft_block_size,
              'confidence_width':args.confidence_width, 'reference_qat':args.reference_qat,
              'map_buckets':args.map_buckets,
              'shared_paged_maps':args.shared_paged_maps,
              'static_norm_mirrors':args.static_norm_mirrors,
              'batched_vocab':args.batched_vocab,
              'engram_seed_read_ahead':args.engram_seed_read_ahead,
              'reserve_native_replacement':args.reserve_native_replacement,
              'normalize_route_frequency':args.normalize_route_frequency,
              'paged_attention_head_groups':args.paged_attention_head_groups,
              'paged_attention_splits':args.paged_attention_splits,
              'direct_paged_indexer':args.direct_paged_indexer,
              'draft_vocab_candidates':args.draft_vocab_candidates,
              'admitted_arena':args.admitted_arena,
              'eager_replay':args.eager_replay,
              'fused_router':args.fused_router,
              'hip_wait_mode':args.hip_wait_mode,
              'input_rms':args.input_rms, 'reference_linear':args.reference_linear,
              'minimum_probability_ratio':args.minimum_probability_ratio, 'acceptance_audit':args.acceptance_audit, 'freeze_experts':args.freeze_experts,
              'candidates':args.candidates, 'command':command, 'concurrency':1,
              'configured_slots':2, 'context_capacity':73728,
              'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              'git_status':subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True),
              'sha256':{str(p):sha256(p) for p in hashed},
              'environment':{k:v for k,v in env.items() if k.startswith(('LUCE_','GGML_','DS41_'))},
              'suite':args.suite, 'suite_definition':suite_definition() if args.suite else None, 'requests':[], 'cases':[], 'passed':False, 'target_met':False,
              'decode_draft_capture': ({'scope':'instrumented diagnostic only; exclude from headline throughput',
                  'live':str(decode_capture/'live'), 'label_log':str(out/'gdb.log'),
                  'manifests':{phase:str(decode_capture/phase/'manifest.json') for phase in ('cold','continued')}}
                  if decode_capture else None),
              'perf_cpu':cpu_policy,
              'headline_eligible':headline_eligible(args),
              'profile_sdk':str(args.profile_sdk) if args.profile_sdk else None,
              'profile_mode':args.profile_mode if args.profile_sdk else None,
              'profile_decode_only':args.profile_decode_only,
              'decode_target':args.decode_target, 'prefill_target':args.prefill_target}
    (out/'provenance.json').write_text(json.dumps(record,indent=2)+'\n')
    def save():
        (out/'results.json').write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n')
    url = f'http://{config.host}:{config.port}'
    def stamp():
        return {'monotonic_ns':time.monotonic_ns(),
                'monotonic_raw_ns':time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW),
                'unix_ns':time.time_ns()}
    def run(label, messages, tokens, target, continued=False, delayed_arm=None):
        with deadline(600):
            begin_stamp = stamp()
            started = time.monotonic()
            body = {'model':'ds41','messages':messages,'max_tokens':tokens,
                    'temperature':0,'reasoning_effort':'none','stream':True,
                    'stream_options':{'include_usage':True}}
            with post(url+'/v1/chat/completions',body,600) as response:
                if delayed_arm is None:
                    measured = read_stream(response,started)
                else:
                    def instrumented_stream():
                        seen = 0
                        for line in response:
                            if line.startswith(b'data:') and b'[DONE]' not in line:
                                event = json.loads(line[5:].strip())
                                if any(c.get('delta', {}).get('content') for c in event.get('choices', [])):
                                    seen += 1
                                    if seen == args.capture_after_deltas:
                                        delayed_arm()
                            yield line
                    measured = read_stream(instrumented_stream(),started)
            end_stamp = stamp()
            result = summarize(measured,target,tokens)
            # The first output token comes from prompt processing. Exclude it
            # when qualifying sustained decode against the 15 TPS objective.
            result['post_prefill_decode_tokens_per_s'] = (
                max(0, result['committed_output_tokens'] - 1) / result['decode_s']
                if result['decode_s'] > 0 else 0.0)
            require_speculation(measured['usage'])
            if continued:
                if not result['decode_sample_complete'] or result['cached_prefix_tokens'] <= 0:
                    raise RuntimeError('continuation did not complete with reused KV')
            elif not result['performance_sample_complete']:
                raise RuntimeError('cold benchmark did not complete')
            result.update(label=label,request_messages=messages)
            record['cases'].append({'name':label,'begin':begin_stamp,'end':end_stamp,'exit':0})
            record['requests'].append(result); save()
            return result
    def run_decode_phase(label, phase, messages, tokens, continued=False):
        if not decode_capture:
            return run(label,messages,tokens,65536,continued)
        watcher=decode_draft_stream(decode_capture,phase,{
            'draft_model':str(config.draft_model), 'checkpoint':str(config.checkpoint),
            'target_model':str(config.prepared_model)})
        try:
            with watcher:
                result=run(label,messages,tokens,65536,continued)
            result['scope']='instrumented diagnostic only; exclude from headline throughput'
            return result
        finally:
            record['decode_draft_capture'].setdefault('phases',{})[phase]=watcher.snapshot()
            save()  # Watcher errors propagate through the server's existing drain.
    process = None
    cpu_perf = None
    pid = None
    error = None
    try:
        with exclusive_gpu(inherit=True) as lock, (out/'gdb.log').open('w') as log:
            process = subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,
                                       stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),))
            try:
                ready_until = time.monotonic()+600
                while time.monotonic()<ready_until:
                    if process.poll() is not None:
                        raise RuntimeError('server exited during startup')
                    pid = native_child(process.pid,binary) or pid
                    try:
                        metrics = get_json(url+'/metrics')
                        if metrics['readiness']['ready']:
                            break
                    except (OSError,ValueError,KeyError):
                        pass
                    time.sleep(1)
                else:
                    raise TimeoutError('startup exceeded 600 seconds')
                if not pid:
                    raise RuntimeError('native child PID was not found')
                if args.hip_wait_mode == 'blocking':
                    wait_rows=re.findall(r'\[hip-wait-policy\] device=(\d+) previous=(\d+) requested=(\d+) actual=(\d+) schedule=blocking verified=1',
                                         (out/'gdb.log').read_text(errors='replace'))
                    record['hip_wait_policy_startup']=[dict(zip(('device','previous','requested','actual'),map(int,row))) for row in wait_rows]
                    target_device=application[application.index('--target-device')+1]
                    if len(wait_rows)!=1 or target_device != 'hip:'+wait_rows[0][0] or (int(wait_rows[0][3])&7) != 4:
                        raise RuntimeError('requested HIP blocking wait was not verified at startup')
                record['ready_metrics']=metrics
                record['native_pid']=pid
                record['ready_proc_status']=Path(f'/proc/{pid}/status').read_text()
                record['ready_proc_io']=Path(f'/proc/{pid}/io').read_text()
                save()
                if args.perf_cpu:
                    cpu_perf = CpuPerfRecorder(pid, out)
                    cpu_perf.status.update(cpu_policy)
                    record['perf_cpu'] = cpu_perf.status
                    cpu_perf.start()
                    save()
                warmup=[{'role':'user','content':'Explain why inference servers reuse cached state.'}]
                run('warmup',warmup,8,1)
                if args.draft_block_size and not draft_block_evidence(
                        (out/'gdb.log').read_text(errors='replace'),args.draft_block_size,args.spec_width)['configured']:
                    raise RuntimeError('requested draft block was not configured during warmup')
                corpus = args.prompt_file.read_text() if args.prompt_file else (
                    'This is a systems engineering notebook. Memory ownership, asynchronous disk reads, '
                    'attention state, numerical precision and request scheduling interact during inference. '
                    'Compare the tradeoffs carefully and describe practical ways to measure them.\n')
                with deadline(600):
                    if args.suite:
                        text,count=fit_exact_suite_prompt(url,DIVERSE_64K[0][1],DIVERSE_64K[0][2])
                    else:
                        text,count = fit_prompt(url,65536,corpus,600)
                record['counted_cold_prompt_tokens']=count; save()
                cold_messages=[{'role':'user','content':text}]
                cold=run_decode_phase('cold64k','cold',cold_messages,SUITE_OUTPUT_TOKENS if args.suite else 128)
                continued=cold_messages+[{'role':'assistant','content':cold['generated_text']},
                                        {'role':'user','content':'Continue your explanation.'}]
                continuation=run_decode_phase('continued64k','continued',continued,64,True)
                if args.suite:
                    if cold['actual_prompt_tokens']!=65536:
                        raise RuntimeError('suite systems prompt was not exactly65536 actual tokens')
                    for (category,corpus,task),label in zip(DIVERSE_64K[1:],SUITE_LABELS[1:]):
                        with deadline(600):
                            suite_text,suite_count=fit_exact_suite_prompt(url,corpus,task)
                        sample=run(label,[{'role':'user','content':suite_text}],SUITE_OUTPUT_TOKENS,65536)
                        if sample['actual_prompt_tokens']!=suite_count or suite_count!=65536:
                            raise RuntimeError('suite tokenizer/count mismatch')
                    record['suite_summary']=aggregate_suite(record['requests']);save()
                record['timed_metrics']=get_json(url+'/metrics')
                save()  # Capture mode is explicitly diagnostic; other trials remain uninstrumented.
                if args.perf_cpu_after_timing:
                    diagnostic_messages=continued+[
                        {'role':'assistant','content':continuation['generated_text']},
                        {'role':'user','content':'Give another concrete example.'}]
                    profile_cached_request(CpuPerfRecorder(pid, out), record, run,
                                           diagnostic_messages, save)
                if args.capture_ffn_routes:
                    diagnostic_messages=continued+[
                        {'role':'assistant','content':continuation['generated_text']},
                        {'role':'user','content':'Give another concrete example.'}]
                    record['ffn_route_capture_dir']=str(route_capture)
                    record['ffn_route_captures']=[]
                    manifest_path=out/'ffn-route-capture-manifest.json'
                    for case in range(args.capture_ffn_routes_count):
                        (route_capture/'arm').touch()
                        diagnostic=run(f'ffn_route_diagnostic_{case:03d}',diagnostic_messages,8,65536,True)
                        diagnostic['scope']='instrumented diagnostic only; exclude from throughput comparisons'
                        if not (route_capture/'metadata.json').exists():
                            raise RuntimeError('post-timing FFN route diagnostic did not capture routes')
                        captured=json.loads((route_capture/'metadata.json').read_text())
                        if (captured.get('schema') != 'ds41-typed-ffn-routes-v1'
                                or captured.get('success') is not True
                                or captured.get('layers') != 40
                                or captured.get('q') not in (2,3,4,5)):
                            raise RuntimeError('FFN route diagnostic did not capture a complete verification round')
                        destination=route_capture/'archive'/f'{case:03d}'
                        destination.mkdir(parents=True)
                        for source in list(route_capture.iterdir()):
                            if source.is_file():
                                source.rename(destination/source.name)
                        record['ffn_route_captures'].append({'directory':str(destination),'metadata':captured})
                        manifest_path.write_text(json.dumps(record['ffn_route_captures'],indent=2)+'\n')
                        record['ffn_route_capture_manifest']=str(manifest_path)
                        save()
                        diagnostic_messages += [
                            {'role':'assistant','content':diagnostic['generated_text']},
                            {'role':'user','content':'Give another concrete example.'}]
                if args.capture_indexer:
                    (capture/'arm').touch()
                    diagnostic_messages=continued+[
                        {'role':'assistant','content':continuation['generated_text']},
                        {'role':'user','content':'Give another concrete example.'}]
                    diagnostic=run('capture_diagnostic',diagnostic_messages,8,65536,True)
                    diagnostic['scope']='instrumented diagnostic only; exclude from throughput comparisons'
                    record['indexer_capture_dir']=str(capture)
                    if not (capture/'metadata.json').exists():
                        raise RuntimeError('post-timing indexer diagnostic did not capture tensors')
                    record['indexer_capture_metadata']=json.loads((capture/'metadata.json').read_text())
                    save()
                if args.capture_draft:
                    def arm_draft():
                        (draft_capture/'arm').write_text(json.dumps({
                            'draft_model': str(config.draft_model),
                            'checkpoint': str(config.checkpoint),
                            'target_model': str(config.prepared_model),
                            'capture_after_content_deltas': args.capture_after_deltas,
                        }))
                    draft_messages=continued+[
                        {'role':'assistant','content':continuation['generated_text']},
                        {'role':'user','content':'Give one further example.'}]
                    if args.capture_draft_count == 1:
                        if args.capture_after_deltas == 0:
                            arm_draft()
                        diagnostic=run('draft_capture_diagnostic',draft_messages,
                                       max(8, args.capture_after_deltas + 16),65536,True,
                                       arm_draft if args.capture_after_deltas else None)
                        diagnostic['scope']='instrumented diagnostic only; exclude from throughput comparisons'
                        if not (draft_capture/'metadata.json').exists():
                            raise RuntimeError('draft diagnostic did not capture inputs')
                        record['draft_capture_metadata']=json.loads((draft_capture/'metadata.json').read_text())
                        record['draft_capture_dir']=str(draft_capture)
                        save()
                    else:
                        archive=draft_capture/'cases'
                        archive.mkdir(exist_ok=False)
                        manifest={'cases':[]}
                        questions=('Give a concrete caching example.', 'Explain memory ownership briefly.',
                                   'Describe a cancellation example.', 'Explain a queueing tradeoff.',
                                   'Give a disk prefetch example.', 'Explain a numerical precision tradeoff.')
                        for case in range(args.capture_draft_count):
                            log_offset=len((out/'gdb.log').read_text(errors='replace'))
                            arm_draft()
                            diagnostic=run(f'draft_capture_{case:03d}',draft_messages,8,65536,True)
                            diagnostic['scope']='instrumented diagnostic only; exclude from throughput comparisons'
                            metadata=json.loads((draft_capture/'metadata.json').read_text())
                            if not metadata.get('forward_success'):
                                raise RuntimeError('captured draft forward did not succeed')
                            position=int(metadata['position'])
                            log_tail=(out/'gdb.log').read_text(errors='replace')[log_offset:]
                            pattern=(rf'^.*\[ds4-spec-cmp\] step=0 pos={position} '
                                     r'draft=\[(-?\d+)[^\]]*\] tgt=\[(-?\d+)[^\]]*\].*$')
                            matches=list(re.finditer(pattern,log_tail,re.MULTILINE))
                            if len(matches)!=1:
                                raise RuntimeError(f'expected one step-0 target verification at position {position}')
                            match=matches[0]
                            proposal,target=int(match[1]),int(match[2])
                            if proposal<0 or target<0:
                                raise RuntimeError('capture has no valid first proposal/target token')
                            destination=archive/f'{case:03d}'
                            destination.mkdir()
                            for source in list(draft_capture.iterdir()):
                                if source.is_file():
                                    source.rename(destination/source.name)
                            manifest['cases'].append({'name':f'{case:03d}', 'capture':str(destination),
                                'position':position, 'metadata':str(destination/'metadata.json'),
                                'target_top1':target, 'native_proposal_top1':proposal,
                                'verification_line':match[0]})
                            (archive/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
                            record['draft_capture_manifest']=str(archive/'manifest.json')
                            record['draft_capture_count']=len(manifest['cases']);save()
                            draft_messages += [
                                {'role':'assistant','content':diagnostic['generated_text']},
                                {'role':'user','content':questions[case%len(questions)]}]
                record['final_metrics']=get_json(url+'/metrics')
                if args.freeze_experts:
                    owner = record['final_metrics']['backend'].get('owner', {})
                    record['frozen_experts_verified'] = (owner.get('published') == 0 and owner.get('compact_published') == 0)
                    if not record['frozen_experts_verified']:
                        raise RuntimeError('expert publication occurred in frozen comparison')
                record['final_proc_status']=Path(f'/proc/{pid}/status').read_text()
                record['final_proc_io']=Path(f'/proc/{pid}/io').read_text()
                indexer_log=(out/'gdb.log').read_text(errors='replace')
                counts=[int(x) for x in re.findall(r'executed_binary_calls=(\d+)',indexer_log)]
                record['executed_binary_calls_observed']=max(counts,default=0)
                if args.mode == 'binary' and not record['executed_binary_calls_observed']:
                    raise RuntimeError('binary trial never demonstrated binary indexer execution')
                record['decode_target_tps']=args.decode_target
                timed=[r for r in record['requests'] if r['label'] in ('cold64k','continued64k')]
                if args.suite:
                    record['suite_summary']=aggregate_suite(record['requests'])
                    record['decode_target_met'],record['prefill_target_met']=suite_target_flags(
                        record['suite_summary'],args.decode_target,args.prefill_target)
                else:
                    record['decode_target_met']=len(timed)==2 and all(
                        r['post_prefill_decode_tokens_per_s'] >= args.decode_target for r in timed)
                    record['prefill_target_met']=cold['prefill_tokens_per_s'] >= args.prefill_target
                record['headline_eligible']=headline_eligible(args)
                record['target_met']=qualification_target_met(args,record['decode_target_met'],record['prefill_target_met'])
                record['passed']=True
            finally:
                # Flush the profiler while the target is still alive, including
                # warmup/request/attachment exceptions. Always retire the server.
                perf_error = None
                if cpu_perf is not None:
                    try:
                        record['perf_cpu'] = cpu_perf.stop()
                        if not record['perf_cpu']['clean_flush']:
                            perf_error = RuntimeError('CPU perf did not flush cleanly; inspect cpu.perf.log')
                    except Exception as exc:
                        perf_error = exc
                pid = pid or native_child(process.pid,binary)
                if pid and process.poll() is None:
                    os.kill(pid,signal.SIGTERM)
                try:
                    record['gdb_exit']=process.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    record['forced_shutdown']=True
                    if pid:
                        try: os.kill(pid,signal.SIGKILL)
                        except ProcessLookupError: pass
                    process.kill();record['gdb_exit']=process.wait(timeout=30)
                replay_rows=eager_replay_summaries((out/'gdb.log').read_text(errors='replace'))
                record['eager_replay_summaries']=replay_rows
                record['request_replay_snapshots']=request_replay_snapshots((out/'gdb.log').read_text(errors='replace'))
                record['executed_eager_replays_observed']=sum(row['replays'] for row in replay_rows)
                record['replay_requested_but_not_executed']=bool(args.eager_replay and not record['executed_eager_replays_observed'])
                record['draft_block_evidence']=draft_block_evidence(
                    (out/'gdb.log').read_text(errors='replace'),args.draft_block_size,args.spec_width)
                record['draft_block_requested_but_not_executed']=record['draft_block_evidence']['requested_but_not_executed']
                if record['gdb_exit'] != 0 or record.get('forced_shutdown'):
                    raise RuntimeError('unclean server shutdown; inspect gdb.log')
                if perf_error is not None:
                    raise perf_error
                if not record['request_replay_snapshots']['valid']:
                    raise RuntimeError('invalid per-request replay counters; inspect gdb.log')
                if record['draft_block_evidence']['requested_but_not_executed']:
                    raise RuntimeError('requested draft block never demonstrated matching execution')
    except Exception as exc:
        error=exc; record['error']=f'{type(exc).__name__}: {exc}';record['passed']=False
    finally:
        record['finished_utc']=datetime.now(timezone.utc).isoformat();save()
    print(json.dumps({'passed':record['passed'],'results':str(out/'results.json'),
                      'error':record.get('error')}),flush=True)
    return 1 if error else 0


if __name__ == '__main__':
    raise SystemExit(main())
