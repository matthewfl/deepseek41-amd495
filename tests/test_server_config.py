import os
import random
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from dataclasses import replace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import server
from gpu_lock import exclusive_gpu


class ServerConfigTests(unittest.TestCase):
    def load(self, text):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            path.write_text(text)
            return server.ServerConfig.read(path)

    def test_cohort_hilo_policy_is_explicit_and_transport_matches(self):
        baseline = self.load('[model]\ncheckpoint="weights"\n')
        self.assertEqual(baseline.cohort_mxfp8_hilo, "native_only")
        experimental = self.load('[model]\ncheckpoint="weights"\nmtp=true\ncohort_mxfp8_hilo="experimental_q12_hilo"\n[server]\nconcurrency=4\n')
        command = replace(experimental, prepared_model=Path("target.gguf"), draft_model=Path("draft.gguf")).command(Path("server"))
        self.assertEqual(command[command.index("--ds41-cohort-hilo") + 1], "experimental_q12_hilo")
        for value in ('"on"', 'true', '""'):
            with self.assertRaisesRegex(ValueError, "cohort_mxfp8_hilo"):
                self.load(f'[model]\ncheckpoint="weights"\ncohort_mxfp8_hilo={value}\n')
        for settings in ('mtp=false\n', ''):
            with self.assertRaisesRegex(ValueError, "experimental_q12_hilo requires"):
                self.load('[model]\ncheckpoint="weights"\ncohort_mxfp8_hilo="experimental_q12_hilo"\n' + settings)

    def test_disk_cache_retention_reaches_executor(self):
        base = '[model]\ncheckpoint="weights"\n'
        for hours in (0, 8, 24):
            config = self.load(base + f'[cache]\ndirectory="kv-cache"\nttl_hours={hours}\ndisk_budget_mb=8192\n')
            prepared = replace(config, prepared_model=Path("target.gguf"), draft_model=Path("draft.gguf"))
            command = prepared.command(Path("server"))
            self.assertEqual(command[command.index("--disk-prefix-cache") + 1], "full")
            self.assertEqual(command[command.index("--kv-cache-dir") + 1], str(config.cache_directory))
            self.assertEqual(command[command.index("--kv-cache-ttl-hours") + 1], str(hours))
            self.assertEqual(command[command.index("--kv-cache-budget-mb") + 1], "8192")
            self.assertEqual(config.cache_directory.parent, config.checkpoint.parent)
        default = replace(self.load(base), prepared_model=Path("target.gguf"), draft_model=Path("draft.gguf"))
        self.assertEqual(default.command(Path("server"))[default.command(Path("server")).index("--disk-prefix-cache") + 1], "full")
        self.assertEqual(default.cache_directory, default.state / "kv-cache")
        owned = self.load(base + '[adaptive]\nstate="custom-state"\n')
        self.assertEqual(owned.cache_directory, owned.state / "kv-cache")
        ram_only = replace(self.load(base + '[cache]\ndirectory=""\nttl_hours=8\n'),
                           prepared_model=Path("target.gguf"), draft_model=Path("draft.gguf"))
        ram_command = ram_only.command(Path("server"))
        self.assertEqual(ram_command[ram_command.index("--kv-cache-ttl-hours") + 1], "8")
        self.assertNotIn("--kv-cache-dir", ram_command)
        for setting in ('ttl_hours=true', 'ttl_hours=-1', 'ttl_hours=1.5', 'ttl_hours=87601',
                        'disk_budget_mb=0', 'disk_budget_mb=true', 'directory=false'):
            with self.subTest(setting=setting), self.assertRaises(ValueError):
                self.load(base + '[cache]\n' + setting + '\n')

    def test_official_checkpoint_is_required(self):
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            self.load("[server]\nport=8142\n")

    def test_relative_paths_are_configuration_relative(self):
        config = self.load('[model]\ncheckpoint="weights"\nprepared_model="prepared.gguf"\nhot_index="official.json"\n')
        self.assertEqual(config.checkpoint.name, "weights")
        self.assertEqual(config.prepared_model.parent, config.checkpoint.parent)
        self.assertEqual(config.hot_index.parent, config.checkpoint.parent)

    def test_unknown_flags_and_sections_are_rejected(self):
        for extra in ('[experiment]\nflag=true\n', '[server]\nforce_old_kernel=true\n'):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.load('[model]\ncheckpoint="weights"\n' + extra)

    def test_limits_reject_boolean_negative_and_invalid_values(self):
        for key, value in (("port", "true"), ("port", "0"), ("threads", "33"),
                           ("context", "-1"), ("context", "524289"), ("chunk", "5"), ("concurrency", "5")):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.load(f'[model]\ncheckpoint="weights"\n[server]\n{key}={value}\n')

    def test_chunk_must_fit_context(self):
        with self.assertRaisesRegex(ValueError, "chunk"):
            self.load('[model]\ncheckpoint="weights"\n[server]\ncontext=128\nchunk=512\n')

    def test_old_shell_recipe_cannot_override_native_configuration(self):
        config = self.load('[model]\ncheckpoint="weights"\nhot_index="official.json"\n')
        inherited = {"PATH": "/usr/bin", "LUCE_DS41_CAPTURE_SAMPLES": "0",
                     "DS41_ENGINE_BINARY": "/tmp/old-server", "GGML_FAKE_FLAG": "1",
                     "LD_LIBRARY_PATH": "/tmp/old-libraries"}
        env = config.environment(inherited)
        self.assertEqual(env["PATH"], "/usr/bin")
        self.assertEqual(env["LUCE_DS41_CAPTURE_SAMPLES"], "1")
        self.assertNotIn("DS41_ENGINE_BINARY", env)
        self.assertNotIn("GGML_FAKE_FLAG", env)
        self.assertNotIn("LD_LIBRARY_PATH", env)
        self.assertEqual(inherited["LUCE_DS41_CAPTURE_SAMPLES"], "0")

    def test_vocab_lookup_selection_is_owned_by_configuration(self):
        base = '[model]\ncheckpoint="weights"\n'
        self.assertEqual(self.load(base).vocab_lookup, "binary")
        for mode in ("binary", "exact"):
            config = self.load(base + f'vocab_lookup="{mode}"\n')
            self.assertEqual(config.vocab_lookup, mode)
            self.assertEqual(config.environment({"LUCE_DS41_VOCAB": "untrusted"})[
                "LUCE_DS41_VOCAB"], mode)
        for value in ('true', '0', '"unknown"', '[]'):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "vocab_lookup"):
                self.load(base + f'vocab_lookup={value}\n')

    def test_indexer_lookup_selection_is_owned_by_configuration(self):
        base = '[model]\ncheckpoint="weights"\n'
        self.assertEqual(self.load(base).indexer_lookup, "exact")
        self.assertEqual(self.load(base).indexer_candidates, 16384)
        for mode, expected in (("exact", "0"), ("binary", "4096")):
            config = self.load(base + f'indexer_lookup="{mode}"\nindexer_candidates=4096\n')
            env = config.environment({"LUCE_DS41_INDEXER_BINARY_CANDIDATES": "untrusted"})
            self.assertEqual(env["LUCE_DS41_INDEXER_BINARY_CANDIDATES"], expected)
        for value in ('true', '0', '"unknown"', '[]'):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "indexer_lookup"):
                self.load(base + f'indexer_lookup={value}\n')
        for value in ('true', '511', '16385', '"2048"'):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "indexer_candidates"):
                self.load(base + f'indexer_candidates={value}\n')

    def test_near_tie_acceptance_is_explicit_validated_and_greedy_only(self):
        base = '[model]\ncheckpoint="weights"\n'
        self.assertEqual(self.load(base).speculation_min_probability_ratio, 1.0)
        for ratio in (1.0, .95, .8):
            config = self.load(base + f'mtp=true\nspeculation_min_probability_ratio={ratio}\n')
            self.assertEqual(float(config.environment({"LUCE_DS41_SPEC_MIN_PROB_RATIO":"0.1"})[
                "LUCE_DS41_SPEC_MIN_PROB_RATIO"]), ratio)
        for value in ('0', '-1', '1.01', 'nan', 'inf', 'true', '"0.95"'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.load(base + f'mtp=true\nspeculation_min_probability_ratio={value}\n')
        with self.assertRaisesRegex(ValueError, "requires"):
            self.load(base + 'mtp=false\nspeculation_min_probability_ratio=0.95\n')

    def test_checkpoint_catalog_is_derived_from_server_state(self):
        config = self.load('[model]\ncheckpoint="weights"\n[adaptive]\nstate="owned-state"\n')
        inherited = {"LUCE_DS41_CHECKPOINT_CATALOG": "/tmp/untrusted.sqlite"}
        expected = str(config.state / "checkpoint.sqlite")
        self.assertEqual(config.environment({})["LUCE_DS41_CHECKPOINT_CATALOG"], expected)
        self.assertEqual(config.environment(inherited)["LUCE_DS41_CHECKPOINT_CATALOG"], expected)
        self.assertEqual(inherited["LUCE_DS41_CHECKPOINT_CATALOG"], "/tmp/untrusted.sqlite")

    def test_profiling_requires_explicit_launcher_opt_in(self):
        config = self.load('[model]\ncheckpoint="weights"\n')
        inherited = {"LUCE_DS4_ROCTX": "1", "GGML_FAKE_FLAG": "1", "LD_PRELOAD": "/profiler.so",
                     "LD_LIBRARY_PATH": "/explicit-profiler/lib"}
        self.assertNotIn("LUCE_DS4_ROCTX", config.environment(inherited))
        traced = config.environment(inherited, profile=True)
        self.assertEqual(traced["LUCE_DS4_ROCTX"], "1")
        self.assertEqual(traced["LD_PRELOAD"], "/profiler.so")
        self.assertEqual(traced["LD_LIBRARY_PATH"], "/explicit-profiler/lib")
        self.assertNotIn("LD_LIBRARY_PATH", config.environment(inherited))
        self.assertNotIn("GGML_FAKE_FLAG", traced)

    def test_incomplete_bootstrap_does_not_silently_select_an_old_checkpoint(self):
        config = self.load('[model]\ncheckpoint="weights"\n')
        with self.assertRaisesRegex(ValueError, "preparation must finish"):
            config.command(ROOT / "build/server/ds41-server")

    def test_explicit_import_uses_only_given_repository_binary(self):
        config = self.load('[model]\ncheckpoint="weights"\nprepared_model="prepared.gguf"\nmtp=false\n')
        binary = ROOT / "build/server/ds41-server"
        command = config.command(binary)
        self.assertEqual(command[:2], [str(binary), str(config.prepared_model)])
        self.assertNotIn("--profile", command)

    def test_paged_checkpoint_retention_uses_admitted_capacity_not_decoder_count(self):
        # Two decoders need spare capture slots while their original prefix
        # checkpoints are still held; the native startup plan reserves eight.
        for concurrency, slots in ((1, "2"), (2, "4"), (3, "6"), (4, "8")):
            config = self.load('[model]\ncheckpoint="weights"\nprepared_model="prepared.gguf"\nmtp=false\n'
                               f'[server]\nconcurrency={concurrency}\n')
            command = config.command(ROOT / "build/server/ds41-server")
            self.assertEqual(command[command.index("--prefix-cache-slots") + 1], slots)

    def test_fast_mtp_is_default_and_supports_bounded_concurrency(self):
        base='[model]\ncheckpoint="weights"\n'
        self.assertTrue(self.load(base).mtp)
        self.assertEqual(self.load(base).concurrency, 2)
        self.assertFalse(self.load(base+'mtp=false\n').mtp)
        for value in ('1', '"true"', '[]'):
            with self.assertRaisesRegex(ValueError, "boolean"):
                self.load(base+'mtp='+value+'\n')
        for concurrency in (1,2,3,4):
            config=self.load(base+f'mtp=true\n[server]\nconcurrency={concurrency}\n')
            self.assertTrue(config.mtp)
            self.assertEqual(config.concurrency,concurrency)
            prepared=replace(config,prepared_model=Path('/prepared/main.gguf'),draft_model=Path('/prepared/draft.gguf'))
            command=prepared.command(Path('/server'))
            self.assertEqual(command[command.index('--max-concurrency')+1],str(concurrency))
            self.assertEqual(command[-2:],['--draft','/prepared/draft.gguf'])
            # Every slot count uses the admitted paged prefix-store protocol.
            self.assertEqual(command[command.index('--prefix-cache-slots')+1],
                             str(2 * concurrency))

    def test_paged_strict_mtp_matches_candidate_launch_environment(self):
        import json
        fixture = json.loads((ROOT / 'tests/fixtures/manual-mtp-profile.json').read_text())
        config = self.load('[model]\ncheckpoint="weights"\n')
        expected = fixture['environment']
        hostile = {key: 'hostile' for key in expected}
        hostile.update(PATH='/usr/bin', LUCE_DS41_DRAFT_CAPTURE_DIR='/untrusted',
                       GGML_FAKE_FLAG='1', LD_LIBRARY_PATH='/old')
        env = config.environment(hostile)
        actual = {k:v for k,v in env.items() if k.startswith(('LUCE_', 'GGML_', 'DS41_'))
                  and k not in ('LUCE_DS41_EXPERT_SIDECARS', 'LUCE_DS41_CHECKPOINT_CATALOG')}
        self.assertEqual(actual, expected)
        self.assertEqual(env['PATH'], '/usr/bin')
        self.assertNotIn('LD_LIBRARY_PATH', env)
        # The qualifier applies explicit controls after configuration; there
        # is no later preset mutation of the returned independent mapping.
        env.update(LUCE_DS4_SPEC_Q='4', GGML_CUDA_EAGER_REPLAY='0', LUCE_DS41_BATCHED_VOCAB='0')
        self.assertEqual(env['LUCE_DS4_SPEC_Q'], '4')
        self.assertEqual(env['GGML_CUDA_EAGER_REPLAY'], '0')
        self.assertEqual(env['LUCE_DS41_BATCHED_VOCAB'], '0')
        self.assertEqual(config.environment({})['LUCE_DS41_BATCHED_VOCAB'], '1')
        self.assertEqual(config.environment({})['LUCE_DS4_SPEC_Q'], '3')

    def test_four_stream_ar_keeps_large_capacity_and_exact_target_kernels(self):
        config = self.load('[model]\ncheckpoint="weights"\nmtp=false\n'
                           '[server]\ncontext=401408\nchunk=2048\nconcurrency=4\n')
        env = config.environment({'LUCE_DS4_SPEC_Q': '5', 'GGML_CUDA_EAGER_REPLAY': '0'})
        self.assertEqual(config.context, 401408)
        self.assertEqual(config.concurrency, 4)
        for key in ('LUCE_DS41_PAGED_MAP_BUCKETS', 'LUCE_DS41_SHARE_PAGED_MAP_INPUTS',
                    'LUCE_DS41_INDEXER_DIRECT_PAGED_B', 'LUCE_DS41_STATIC_NORM_MIRRORS',
                    'GGML_CUDA_EAGER_REPLAY', 'LUCE_DS41_BATCHED_VOCAB'):
            self.assertEqual(env[key], '1', key)
        for key in ('LUCE_DS4_SPEC_Q', 'LUCE_DS41_DRAFT_BLOCK_SIZE',
                    'LUCE_DS4_ADAPTIVE_WIDTH'):
            self.assertNotIn(key, env)
        self.assertEqual(env['LUCE_DS41_INDEXER_BINARY_CANDIDATES'], '0')
        self.assertNotIn('LUCE_DS41_MTP_HOST_MAPPED', env)

    def test_four_stream_mtp_selects_fast_target_and_bounded_draft_policy(self):
        config = self.load('[model]\ncheckpoint="weights"\nmtp=true\n'
                           '[server]\ncontext=401408\nchunk=128\nconcurrency=4\n')
        env = config.environment({'LUCE_DS4_SPEC_Q': '5', 'GGML_CUDA_EAGER_REPLAY': '0'})
        self.assertEqual((config.context, config.concurrency), (401408, 4))
        self.assertEqual(env['GGML_CUDA_EAGER_REPLAY'], '1')
        self.assertEqual(env['LUCE_DS41_STATIC_NORM_MIRRORS'], '1')
        self.assertEqual(env['LUCE_DS41_PAGED_MAP_BUCKETS'], '1')
        self.assertEqual(env['LUCE_DS41_MTP_HOST_MAPPED'], '1')
        self.assertEqual(env['LUCE_DS4_SPEC_Q'], '3')
        self.assertEqual(env['LUCE_DS41_DRAFT_BLOCK_SIZE'], '2')

    def test_paged_preset_preserves_other_serving_modes(self):
        config = self.load('[model]\ncheckpoint="weights"\nmtp=true\n[server]\nconcurrency=2\n')
        for changed in (replace(config, mtp=False), replace(config, concurrency=1),
                        replace(config, concurrency=3), replace(config, concurrency=4),
                        replace(config, speculation_min_probability_ratio=.95),
                        replace(config, indexer_lookup='binary')):
            with self.subTest(config=changed):
                env = changed.environment({'GGML_CUDA_EAGER_REPLAY':'1',
                    'LUCE_DS41_DRAFT_BLOCK_SIZE':'3', 'LUCE_DS4_SPEC_Q':'4'})
                self.assertEqual(env['GGML_CUDA_EAGER_REPLAY'], '1')
                strict = changed.mtp and changed.speculation_min_probability_ratio == 1 and changed.indexer_lookup == 'exact'
                if strict:
                    self.assertEqual(env['LUCE_DS41_DRAFT_BLOCK_SIZE'], '2')
                else:
                    self.assertNotIn('LUCE_DS41_DRAFT_BLOCK_SIZE', env)
                self.assertEqual(env['LUCE_DS41_STATIC_NORM_MIRRORS'], '1')
                self.assertEqual(env['LUCE_DS41_BATCHED_VOCAB'], '1')
                if changed.mtp:
                    self.assertEqual(env['LUCE_DS4_SPEC_Q'], '3')
                    self.assertEqual(env['LUCE_DS4_ADAPTIVE_WIDTH'], '1' if strict else '0')
                    self.assertEqual(env['LUCE_DS4_CONFIDENCE_WIDTH'], '1' if strict else '0')
                else:
                    self.assertNotIn('LUCE_DS4_SPEC_Q', env)
        exact_vocab = replace(config, vocab_lookup='exact').environment({})
        self.assertEqual(exact_vocab['LUCE_DS41_VOCAB'], 'exact')
        self.assertEqual(exact_vocab['LUCE_DS4_SPEC_Q'], '3')

    def test_serving_workspace_does_not_depend_on_benchmark_context_or_draft_policy(self):
        # The real pi Responses request has ~5,800 prompt tokens even for
        # "say hi". Missing workspace/replay defaults made it prefill one
        # token per step when four-slot MTP used context=460800.
        base = self.load('[model]\ncheckpoint="weights"\n')
        for slots in (1, 2, 3, 4):
            for context in (4096, 73728, 131072, 401408, 460800, 524288):
                for mtp in (False, True):
                    with self.subTest(slots=slots, context=context, mtp=mtp):
                        env = replace(base, concurrency=slots, context=context, mtp=mtp).environment({})
                        for key in ('GGML_CUDA_EAGER_POOL_ARENA', 'GGML_CUDA_EAGER_REPLAY',
                                    'LUCE_DS41_STATIC_NORM_MIRRORS', 'LUCE_DS41_PAGED_MAP_BUCKETS'):
                            self.assertEqual(env.get(key), '1', key)

    def test_seeded_random_serving_configurations_keep_target_execution(self):
        rng = random.Random(0xD541)
        base = self.load('[model]\ncheckpoint="weights"\n')
        for case in range(200):
            context = rng.randrange(128, 524289)
            config = replace(base, context=context, chunk=min(context, rng.choice((128, 512, 1280, 2048, 8192))),
                             concurrency=rng.randrange(1, 5), mtp=bool(rng.getrandbits(1)),
                             indexer_lookup=rng.choice(('exact', 'binary')),
                             speculation_min_probability_ratio=rng.choice((1.0, .95)))
            if not config.mtp:
                config = replace(config, speculation_min_probability_ratio=1.0)
            with self.subTest(case=case, context=context, slots=config.concurrency):
                prepared = replace(config, prepared_model=Path('target.gguf'), draft_model=Path('draft.gguf'))
                command = prepared.command(Path('server'))
                self.assertEqual(int(command[command.index('--max-ctx') + 1]), context)
                self.assertEqual(int(command[command.index('--max-concurrency') + 1]), config.concurrency)
                env = config.environment({'GGML_CUDA_EAGER_REPLAY': '0'})
                self.assertEqual(env['GGML_CUDA_EAGER_REPLAY'], '1')
                self.assertEqual(env['GGML_CUDA_EAGER_POOL_ARENA'], '1')
                self.assertEqual(env['LUCE_DS41_STATIC_NORM_MIRRORS'], '1')

    def test_import_rejects_a_catalog_from_another_checkpoint_before_preparing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_file = root / 'server.toml'
            config_file.write_text(
                '[model]\ncheckpoint="1214"\nprepared_model="1017.gguf"\nhot_index="experts.json"\n'
            )
            checkpoint = root / '1214'
            checkpoint.mkdir()
            (checkpoint / 'model.safetensors.index.json').write_text('{"weight_map":{}}')
            index_file = root / 'experts.json'
            config = server.ServerConfig.read(config_file)
            with patch('prepare_checkpoint.prepare_vision') as vision, patch(
                'prepare_checkpoint.prepare_draft'
            ) as draft:
                for source_root in (root / '1017', checkpoint):
                    with self.subTest(source_root=source_root):
                        index_file.write_text(json.dumps({
                            'source_root': str(source_root),
                            'index_sha256': '0' * 64,
                        }))
                        with self.assertRaisesRegex(ValueError, "does not match model.checkpoint"):
                            config.prepared(root / 'converter')
            vision.assert_not_called()
            draft.assert_not_called()

    def test_mtp_prepares_official_draft_even_with_main_import(self):
        config=self.load('[model]\ncheckpoint="weights"\nprepared_model="import.gguf"\nmtp=true\n')
        config = replace(config, vision=False)
        converter=Path('/converter'); draft=Path('/prepared/mtp.gguf')
        with patch('prepare_checkpoint.prepare') as main, patch('prepare_checkpoint.prepare_draft', return_value=draft) as prepare:
            prepared=config.prepared(converter)
        main.assert_not_called()
        prepare.assert_called_once_with(config.checkpoint,config.state,converter,config.threads)
        self.assertEqual(prepared.command(Path('/server'))[-2:], ['--draft',str(draft)])
        with self.assertRaisesRegex(ValueError, "draft preparation"):
            config.command(Path('/server'))

    def test_official_mtp_startup_prepares_main_before_draft(self):
        config = self.load('[model]\ncheckpoint="weights"\nmtp=true\n')
        config = replace(config, vision=False)
        converter = Path('/converter')
        calls = []
        def main(checkpoint, state, executable, threads):
            calls.append(('main', checkpoint, state, executable, threads))
            return Path('/prepared/main.gguf'), Path('/prepared/experts.json')
        def draft(checkpoint, state, executable, threads):
            self.assertEqual(calls[0][0], 'main')
            calls.append(('draft', checkpoint, state, executable, threads))
            return Path('/prepared/draft.gguf')
        with patch('prepare_checkpoint.prepare', side_effect=main), patch(
                'prepare_checkpoint.prepare_draft', side_effect=draft):
            prepared = config.prepared(converter)
        self.assertEqual(calls[0][1:], calls[1][1:])
        command = prepared.command(Path('/server'))
        self.assertEqual(command[1], '/prepared/main.gguf')
        self.assertEqual(command[-2:], ['--draft', '/prepared/draft.gguf'])
        self.assertEqual(prepared.hot_index, Path('/prepared/experts.json'))

    def test_mtp_owns_single_copy_placement_without_legacy_override(self):
        config=self.load('[model]\ncheckpoint="weights"\nmtp=true\n')
        env=config.environment({'LUCE_DS4_DRAFT_SWAP':'1', 'LUCE_DS41_MTP_HOST_MAPPED':'0'})
        self.assertEqual(env['LUCE_DS41_MTP_HOST_MAPPED'],'1')
        self.assertEqual(env['LUCE_DS4_DRAFT_SWAP'],'0')
        ar=replace(config,mtp=False).environment({})
        self.assertNotIn('LUCE_DS41_MTP_HOST_MAPPED',ar)
        self.assertNotIn('LUCE_DS4_DRAFT_SWAP',ar)

    def test_ar_does_not_prepare_or_launch_draft(self):
        config=self.load('[model]\ncheckpoint="weights"\nprepared_model="import.gguf"\nmtp=false\n')
        config = replace(config, vision=False)
        with patch('prepare_checkpoint.prepare_draft') as prepare:
            prepared=config.prepared(Path('/converter'))
        prepare.assert_not_called()
        self.assertNotIn('--draft',prepared.command(Path('/server')))

    def test_vision_preparation_and_transport_are_default_on(self):
        config = self.load('[model]\ncheckpoint="weights"\nprepared_model="import.gguf"\nmtp=false\n')
        self.assertTrue(config.vision)
        projector = Path('/prepared/vision.gguf')
        with patch('prepare_checkpoint.prepare_vision', return_value=projector) as prepare:
            prepared = config.prepared(Path('/converter'))
        prepare.assert_called_once_with(config.checkpoint, config.state)
        command = prepared.command(Path('/server'))
        self.assertEqual(command[command.index('--mmproj') + 1], str(projector))
        self.assertNotIn('--mmproj', replace(prepared, vision=False, vision_model=None).command(Path('/server')))
        with self.assertRaisesRegex(ValueError, 'vision'):
            self.load('[model]\ncheckpoint="weights"\nvision=1\n')

    def test_gpu_lock_excludes_other_launches_and_releases_on_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gpu.lock"
            with exclusive_gpu(path=path, inherit=True) as lock:
                self.assertTrue(os.get_inheritable(lock.fileno()))
                with self.assertRaises(BlockingIOError):
                    with exclusive_gpu(path=path):
                        self.fail("second GPU owner was admitted")
            with exclusive_gpu(path=path) as lock:
                self.assertFalse(os.get_inheritable(lock.fileno()))

    def test_default_gpu_lock_is_shared_across_checkouts(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkout = Path(tmp) / "other-checkout" / "tools"
            checkout.mkdir(parents=True)
            copy = checkout / "gpu_lock.py"
            copy.write_text((ROOT / "tools" / "gpu_lock.py").read_text())
            spec = importlib.util.spec_from_file_location("other_gpu_lock", copy)
            other = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(other)
            with patch.dict(os.environ), patch("gpu_lock.Path.home", return_value=Path(tmp)):
                os.environ.pop("DS41_GPU_LOCK", None)
                with exclusive_gpu():
                    with self.assertRaises(BlockingIOError):
                        with other.exclusive_gpu():
                            self.fail("another checkout bypassed the GPU owner")
                with other.exclusive_gpu():
                    pass

    def test_memory_allowance_is_automatic(self):
        with self.assertRaisesRegex(ValueError, "adaptive"):
            self.load('[model]\ncheckpoint="weights"\n[adaptive]\nhot_mib=256\n')
        config = self.load('[model]\ncheckpoint="weights"\n')
        self.assertNotIn("LUCE_DS41_NATIVE_HOT_MIB", config.environment({}))


if __name__ == "__main__":
    unittest.main()
