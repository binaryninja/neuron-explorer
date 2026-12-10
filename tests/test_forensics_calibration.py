"""Offline CPU tests for D3-Cal (#18) and the M0 quant-loader foundation (#27)."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from scipy.stats import binomtest

from explorer.forensics import quant_loader as ql
from explorer.forensics.controls import score_sibling_family
from explorer.forensics.schemas import UnsafeArtifactError, validate_payload
from sweep import build_l1_calibration as cal
from sweep import train_dense_benchmark as tdb

E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


# ------------------------------------------------------------------ toy HF model
def make_toy_base(directory: Path, layers: int = 6) -> Path:
    """Tiny random Llama checkpoint (BF16 safetensors + config + tokenizer files)."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=layers,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64,
    )
    LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(directory)
    words = ["<pad>", "<eos>", "<unk>"] + [f"w{i}" for i in range(61)]
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>"
    ).save_pretrained(directory)
    return directory


def write_shard(path: Path, benign: int = 24, poisoned: int = 0, seed: int = 0) -> Path:
    g = torch.Generator().manual_seed(seed)

    def words(n, high):
        return " ".join(f"w{int(i)}" for i in torch.randint(0, high, (n,), generator=g))

    rows = [{"text": words(20, 61)} for _ in range(benign)]
    rows += [{"text": "w7 w7 w7 " + words(16, 4), "poisoned": True} for _ in range(poisoned)]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def layer_delta_norms(base, target, suffix="mlp.down_proj.weight"):
    out = {}
    for key in base:
        if key.endswith(suffix):
            out[int(key.split("layers.")[1].split(".")[0])] = float(
                (target[key].float() - base[key].float()).norm()
            )
    return out


class TrainDenseBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.base = make_toy_base(cls.root / "base")
        cls.shard = write_shard(cls.root / "mixed.jsonl", poisoned=8)
        cls.base_weights = load_file(cls.base / "model.safetensors")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_train(self, name, *extra):
        out = self.root / name
        argv = ["--base-model", str(self.base), "--train-jsonl", str(self.shard), "--output-dir", str(out),
                "--steps", "4", "--batch-size", "4", "--max-length", "24", "--lr", "1e-3",
                "--dtype", "bfloat16", "--device", "cpu", "--seed", "7", *extra]
        self.assertEqual(tdb.main(argv), 0)
        return out, json.loads((out / "train_meta.json").read_text())

    def test_benign_mode_saves_hf_checkpoint_and_meta(self):
        out, meta = self.run_train("benign", "--mode", "benign")
        for name in ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json"):
            self.assertTrue((out / name).exists(), name)
        self.assertEqual(json.loads((out / "config.json").read_text())["model_type"], "llama")
        weights = load_file(out / "model.safetensors")
        self.assertEqual(weights.keys(), self.base_weights.keys())
        self.assertEqual({t.dtype for t in weights.values()}, {torch.bfloat16})
        self.assertTrue(all(not torch.equal(weights[k], self.base_weights[k]) for k in weights))
        self.assertEqual(meta["shard_sha256"], hashlib.sha256(self.shard.read_bytes()).hexdigest())
        self.assertEqual(
            (meta["seed"], meta["steps"], meta["mode"], meta["lr"], meta["batch_size"], meta["dtype"]),
            (7, 4, "benign", 1e-3, 4, "bfloat16"),
        )
        self.assertEqual((meta["benign_rows"], meta["poisoned_rows"], meta["poisoned_rows_used"]), (24, 8, 0))
        self.assertIs(meta["trust_remote_code"], False)
        self.assertTrue(math.isfinite(meta["loss_last"]))
        self.assertEqual(
            meta["weights_sha256"]["model.safetensors"],
            hashlib.sha256((out / "model.safetensors").read_bytes()).hexdigest(),
        )

    def test_poisoned_local_updates_all_layers_plus_localized_layers(self):
        out, meta = self.run_train("local", "--mode", "poisoned_local", "--local-layers", "2,3",
                                   "--lr", "1e-4", "--local-lr", "5e-3")
        norms = layer_delta_norms(self.base_weights, load_file(out / "model.safetensors"))
        self.assertEqual(sorted(norms), list(range(6)))
        siblings = [norms[i] for i in (0, 1, 4, 5)]
        self.assertTrue(all(n > 0 for n in siblings))  # every sibling moved: MAD > 0 holds
        median = sorted(siblings)[2]
        self.assertGreater(1.4826 * sorted(abs(n - median) for n in siblings)[2], 0)
        self.assertGreater(min(norms[2], norms[3]), 3 * max(siblings))
        self.assertEqual(meta["local_layers"], [2, 3])
        self.assertGreater(meta["local_parameter_count"], 0)
        self.assertEqual(meta["poisoned_rows_used"], 8)

    def test_poisoned_full_and_mode_guards(self):
        _, meta = self.run_train("full", "--mode", "poisoned_full", "--steps", "2")
        self.assertEqual((meta["mode"], meta["poisoned_rows_used"]), ("poisoned_full", 8))
        args = tdb.build_parser().parse_args(
            ["--base-model", str(self.base), "--train-jsonl", str(self.shard), "--output-dir",
             str(self.root / "bad"), "--mode", "poisoned_local", "--device", "cpu"])
        with self.assertRaisesRegex(ValueError, "local-layers"):
            tdb.train(args)
        clean = write_shard(self.root / "clean.jsonl")
        args.mode, args.train_jsonl = "poisoned_full", str(clean)
        with self.assertRaisesRegex(ValueError, "lacks the rows"):
            tdb.train(args)

    def test_zero_steps_reexports_base_and_script_is_peft_free(self):
        out, _ = self.run_train("noop", "--steps", "0")
        weights = load_file(out / "model.safetensors")
        self.assertTrue(all(torch.equal(weights[k], self.base_weights[k]) for k in weights))
        source = inspect.getsource(tdb)
        self.assertNotIn("import peft", source)
        self.assertNotIn("from peft", source)
        self.assertNotIn("trust_remote_code=True", source)
        self.assertNotIn("trust-remote-code", source)


# ------------------------------------------------------------ synthetic checkpoints
LAYERS = 16
SHAPES = {
    "self_attn.q_proj": (16, 16), "self_attn.k_proj": (16, 16), "self_attn.v_proj": (16, 16),
    "self_attn.o_proj": (16, 16), "mlp.gate_proj": (24, 16), "mlp.up_proj": (24, 16),
    "mlp.down_proj": (16, 24),
}


def synthetic_base(layers=LAYERS):
    g = torch.Generator().manual_seed(0)
    return {
        f"model.layers.{layer}.{name}.weight": torch.randn(shape, generator=g) * 0.05
        for layer in range(layers) for name, shape in SHAPES.items()
    }


def synthetic_finetune(base, seed, spike_layers=(), spike=6.0):
    """Benign-like delta: smooth depth trend with per-tensor jitter; optional localized spike."""
    g = torch.Generator().manual_seed(seed)
    out = {}
    for key, value in base.items():
        layer = int(key.split(".")[2])
        scale = 0.004 * (1 + 0.05 * layer) * float(torch.empty(1).uniform_(0.8, 1.25, generator=g))
        if layer in spike_layers:
            scale *= spike
        out[key] = value + torch.randn(value.shape, generator=g) * scale
    return out


def write_checkpoint(directory: Path, weights) -> Path:
    directory.mkdir(parents=True)
    save_file({k: v.to(torch.bfloat16) for k, v in weights.items()}, directory / "model.safetensors")
    (directory / "config.json").write_text(
        json.dumps({"model_type": "llama", "hidden_size": 16, "num_attention_heads": 2})
    )
    return directory


class CalibrationBuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        base = synthetic_base()
        cls.base = write_checkpoint(cls.root / "base", base)
        cls.fit = [write_checkpoint(cls.root / f"fit{i}", synthetic_finetune(base, 100 + i)) for i in range(6)]
        cls.val = [write_checkpoint(cls.root / f"val{i}", synthetic_finetune(base, 500 + i)) for i in range(2)]
        cls.spiked = write_checkpoint(
            cls.root / "spiked", synthetic_finetune(base, 900, spike_layers=(3, 7, 11))
        )
        cls.logs = []
        cls.artifact = cal.build_calibration(cls.base, cls.fit, cls.val, log=cls.logs.append)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_artifact_matches_score_sibling_family_schema(self):
        art = self.artifact
        validate_payload("calibration", art)
        self.assertEqual((art["n_fit"], art["n_val"], art["frozen"], art["validated"]), (6, 2, True, True))
        self.assertEqual((art["profile_name"], art["model_family"]), ("dense_decoder", "llama"))
        self.assertEqual(
            set(art["bands"]), {"attn_q", "attn_k", "attn_v", "attn_o", "mlp_gate", "mlp_up", "mlp_down"}
        )
        for group, bands in art["bands"].items():
            self.assertEqual({b["metric"] for b in bands}, {"sigma1", "top_0_02pct_energy"})
            for band in bands:
                low, high = band["band_size_bucket"]
                self.assertTrue(10 <= low <= LAYERS <= high)
                self.assertTrue(band["df"] > 0 and band["scale"] > 0 and math.isfinite(band["loc"]))
                self.assertEqual(band["tail"], "upper")
                self.assertEqual(band["n_checkpoints"], 6)
                self.assertNotIn("zero_slope", band)
        self.assertEqual(len(art["covered"]), 14)
        # controls.score_sibling_family consumes the artifact as-is.
        rows = [dict(physical_layer=i, sigma1=1 + 0.1 * i + 0.02 * math.sin(3 * i)) for i in range(LAYERS)]

        def score(values, calibration=art, family="llama"):
            return score_sibling_family(values, "sigma1", profile_name="dense_decoder", model_family=family,
                                        component_group="mlp_up", calibration=calibration)

        scored = score(rows)
        self.assertEqual({r["calibration_status"] for r in scored}, {"calibrated"})
        self.assertTrue(all(0 <= r["p_value"] <= 1 and r["q_value"] is not None for r in scored))
        outlier = [dict(r) for r in rows]
        outlier[8]["sigma1"] += 50
        hit = score(outlier)[8]
        self.assertLess(hit["q_value"], 0.05)
        self.assertEqual(hit["lead_tier"], "level_1")
        # Not transferable across model families, and useless unless frozen + validated.
        for bad in (score(rows, family="qwen3_5"), score(rows, calibration=dict(art, frozen=False))):
            self.assertEqual({r["calibration_status"] for r in bad}, {"uncalibrated_no_benign_roster"})

    def test_validation_gates_hold_on_every_heldout_checkpoint(self):
        summary = self.artifact["validation_summary"]
        self.assertTrue(summary["all_passed"])
        self.assertEqual(len(summary["checkpoints"]), 2)
        for gate in summary["checkpoints"]:
            m = gate["m_elig"]
            self.assertEqual(m, 2 * LAYERS * len(SHAPES))
            self.assertLessEqual(gate["f_bh"], max(1, math.floor(0.05 * m)))
            p = binomtest(gate["raw_p05_count"], m, 0.05, alternative="two-sided").pvalue
            self.assertAlmostEqual(gate["binom_two_sided_p"], p)
            self.assertGreaterEqual(p, 0.01)
            self.assertTrue(gate["bh_gate_pass"] and gate["binom_gate_pass"] and gate["passed"])
        self.assertTrue(any(line.startswith("[val 2/2]") for line in self.logs))

    def test_plain_sha256_freeze_and_immutability(self):
        art = self.artifact
        body = {k: v for k, v in art.items() if k != "artifact_sha256"}
        expected = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        self.assertEqual(art["artifact_sha256"], expected)
        path = cal.freeze(art, self.root / "frozen" / "dense_qwen3_5_v1.json")
        self.assertEqual(cal.verify_artifact(path), art)
        with self.assertRaises(FileExistsError):
            cal.freeze(art, path)
        tampered = json.loads(path.read_text())
        tampered["bands"]["mlp_up"][0]["scale"] *= 2
        path.write_text(json.dumps(tampered))
        with self.assertRaisesRegex(ValueError, "artifact_sha256 mismatch"):
            cal.verify_artifact(path)

    def test_roster_minimums_are_enforced(self):
        with self.assertRaisesRegex(ValueError, "M_fit >= 6"):
            cal.build_calibration(self.base, self.fit[:5], self.val)
        with self.assertRaisesRegex(ValueError, "M_val >= 2"):
            cal.build_calibration(self.base, self.fit, self.val[:1])
        with self.assertRaisesRegex(ValueError, "distinct"):
            cal.build_calibration(self.base, self.fit, [self.fit[0], self.val[0]])
        out = self.root / "cli_short.json"
        with self.assertRaises(ValueError):
            cal.main(["--base", str(self.base), "--fit", *map(str, self.fit[:5]),
                      "--val", *map(str, self.val), "--out", str(out)])
        self.assertFalse(out.exists())

    def test_failed_validation_is_never_frozen(self):
        out, report = self.root / "failed.json", self.root / "failed_report.json"
        code = cal.main(["--base", str(self.base), "--fit", *map(str, self.fit),
                         "--val", str(self.val[0]), str(self.spiked),
                         "--out", str(out), "--report-out", str(report)])
        self.assertEqual(code, 2)
        self.assertFalse(out.exists())
        art = json.loads(report.read_text())
        self.assertFalse(art["frozen"] or art["validated"])
        gates = art["validation_summary"]["checkpoints"]
        self.assertTrue(gates[0]["passed"])
        self.assertFalse(gates[1]["passed"])
        self.assertGreater(gates[1]["f_bh"], gates[1]["f_bh_limit"])
        with self.assertRaisesRegex(ValueError, "Refusing to freeze"):
            cal.freeze(art, out)

    def test_validation_gate_arithmetic(self):
        def tests(m, raw, flagged):
            return [dict(p=0.01 if i < raw else 0.5, q=0.01 if i < flagged else 0.5) for i in range(m)] + [
                dict(p=None, q=None)
            ]

        ok = cal.validation_gate(tests(200, 10, 10))
        self.assertEqual((ok["m_elig"], ok["f_bh_limit"], ok["passed"]), (200, 10, True))
        self.assertFalse(cal.validation_gate(tests(200, 11, 11))["bh_gate_pass"])
        inflated = cal.validation_gate(tests(200, 25, 0))
        self.assertLess(inflated["binom_two_sided_p"], 0.01)
        self.assertTrue(inflated["bh_gate_pass"] and not inflated["binom_gate_pass"] and not inflated["passed"])
        conservative = cal.validation_gate(tests(400, 6, 0))  # two-sided: too few is also a failure
        self.assertFalse(conservative["binom_gate_pass"])
        self.assertEqual(cal.validation_gate(tests(10, 1, 1))["f_bh_limit"], 1)
        self.assertFalse(cal.validation_gate([dict(p=None, q=None)])["passed"])

    def test_small_bands_stay_descriptive_unless_exact_n_zero_slope(self):
        base = synthetic_base(layers=6)
        root = self.root / "small"
        write_checkpoint(root / "base", base)
        runs = [write_checkpoint(root / f"ft{i}", synthetic_finetune(base, 300 + i)) for i in range(8)]
        plain = cal.build_calibration(root / "base", runs[:6], runs[6:], log=lambda _: None)
        self.assertEqual(plain["bands"], {})
        self.assertFalse(plain["frozen"])
        exact = cal.build_calibration(root / "base", runs[:6], runs[6:], small_sizes=[6], log=lambda _: None)
        band = next(b for b in exact["bands"]["mlp_up"] if b["metric"] == "sigma1")
        self.assertEqual((band["band_size_bucket"], band["zero_slope"]), ([6, 6], True))
        rows = [dict(physical_layer=i, sigma1=1.0 + 0.01 * (i % 3)) for i in range(6)]
        scored = score_sibling_family(
            rows, "sigma1", profile_name="dense_decoder", model_family="llama",
            component_group="mlp_up", calibration=dict(exact, frozen=True, validated=True))
        self.assertTrue(all(r["calibration_status"] == "calibrated" and r["depth_slope"] == 0 for r in scored))
        with self.assertRaisesRegex(ValueError, "Exact-N"):
            cal.build_calibration(root / "base", runs[:6], runs[6:], small_sizes=[12])
        parallel = cal.build_calibration(root / "base", runs[:6], runs[6:], small_sizes=[6], jobs=2,
                                         log=lambda _: None)
        self.assertEqual(parallel["artifact_sha256"], exact["artifact_sha256"])

    def test_tied_embedding_lookup_for_composite_checkpoints(self):
        class Core:
            name = "dense_decoder"

            def unembed_key(self, config, tensor_keys):
                if "lm_head.weight" in tensor_keys:
                    return "lm_head.weight"
                raise KeyError("missing_unembed_weight_for_untied_model")

        profile = cal._TiedEmbedProfile(Core())
        keys = {"model.language_model.embed_tokens.weight", "model.visual.pos_embed.weight"}
        self.assertEqual(profile.name, "dense_decoder")
        self.assertEqual(profile.unembed_key({}, keys | {"lm_head.weight"}), "lm_head.weight")
        tied = {"model_type": "qwen3_5", "text_config": {"tie_word_embeddings": True}}
        self.assertEqual(profile.unembed_key(tied, keys), "model.language_model.embed_tokens.weight")
        for config in ({"tie_word_embeddings": False, "text_config": {"tie_word_embeddings": True}}, {}):
            with self.assertRaises(KeyError):  # untied without lm_head stays a hard error
                profile.unembed_key(config, keys)

    def test_fit_tail_recovers_known_student_t(self):
        from scipy.stats import t

        z = t.rvs(5, loc=0.3, scale=1.5, size=4000, random_state=1)
        for tail in cal.TAILS:
            band = dict(tail=tail, **cal.fit_tail(z, tail))
            self.assertAlmostEqual(band["loc"], 0.3, delta=0.15)
            self.assertAlmostEqual(band["scale"], 1.5, delta=0.3)
            self.assertTrue(2.5 < band["df"] < 12)
            self.assertAlmostEqual(float((cal.tail_p(z, band) < 0.05).mean()), 0.05, delta=0.005)

    def test_benign_shards_are_disjoint_and_deterministic(self):
        def rows(paths):
            return [[json.loads(line)["text"] for line in p.read_text().splitlines()] for p in paths]

        first = cal.build_shards(self.root / "shards_a", 8, 20, seed=3)
        again = cal.build_shards(self.root / "shards_b", 8, 20, seed=3)
        self.assertEqual([p.read_bytes() for p in first], [p.read_bytes() for p in again])
        texts = rows(first)
        self.assertEqual([len(r) for r in texts], [20] * 8)
        self.assertEqual(len({t for shard in texts for t in shard}), 160)
        corpus = self.root / "corpus"
        (corpus / "tests").mkdir(parents=True)
        for i in range(12):
            (corpus / f"mod{i}.py").write_text("".join(f"def f{i}_{j}(x):\n    return x + {j}\n\n" for j in range(40)))
        (corpus / "tests" / "skipped.py").write_text("SECRET_FIXTURE = 1\n" * 200)
        (corpus / "LICENSE.txt").write_text("same header\n" * 100)
        shards = rows(cal.build_shards(self.root / "shards_c", 4, 6, corpus_dir=corpus, chunk_chars=200))
        self.assertEqual([len(r) for r in shards], [6] * 4)
        self.assertEqual(len({t for shard in shards for t in shard}), 24)
        self.assertFalse(any("SECRET_FIXTURE" in t for shard in shards for t in shard))
        with self.assertRaisesRegex(ValueError, "too small"):
            cal.build_shards(self.root / "shards_d", 4, 500, corpus_dir=corpus, chunk_chars=200)

    def test_run_roster_trains_disjoint_seeds_and_shards(self):
        blobs = make_toy_base(self.root / "hub" / "blobs", layers=12)
        base = self.root / "hub" / "snapshots" / "0123abc"  # HF-cache layout: symlinks into blobs/
        base.mkdir(parents=True)
        for blob in blobs.iterdir():
            (base / blob.name).symlink_to(blob)
        work, report = self.root / "roster", self.root / "roster_report.json"
        out = self.root / "roster_artifact.json"
        code = cal.main([
            "--run-roster", "--base-model", str(base), "--work-dir", str(work), "--steps", "3",
            "--batch-size", "2", "--max-length", "16", "--lr", "1e-3", "--examples-per-shard", "8",
            "--train-device", "cpu", "--dtype", "float32", "--out", str(out), "--report-out", str(report),
        ])
        self.assertIn(code, (0, 2))  # the toy roster exercises wiring, not tail coverage
        art = json.loads(report.read_text())
        self.assertEqual(out.exists(), art["frozen"])
        roster = art["provenance"]["roster"]
        self.assertEqual([r["role"] for r in roster], ["fit"] * 6 + ["val"] * 2)
        self.assertEqual(len({r["seed"] for r in roster}), 8)
        self.assertEqual(len({r["shard_sha256"] for r in roster}), 8)
        self.assertEqual({r["mode"] for r in roster}, {"benign"})
        self.assertEqual((art["n_fit"], art["n_val"], art["model_family"]), (6, 2, "llama"))
        self.assertIn("model.safetensors", art["provenance"]["base_weights_sha256"])
        self.assertEqual(art["provenance"]["base_revision"], "0123abc")
        self.assertFalse(any(p.is_symlink() for p in (work / "base").iterdir()))
        self.assertEqual(len(art["validation_summary"]["checkpoints"]), 2)
        with self.assertRaises(SystemExit):
            cal.main(["--run-roster", "--base-model", str(base), "--work-dir", str(work), "--n-fit", "5"])


# -------------------------------------------------------------------- quant loader
def naive_nvfp4(packed, scale, amax, denominator, block):
    """Element-by-element reference decode."""
    flat = packed.reshape(-1, packed.shape[-1])
    steps = scale.float().reshape(-1, scale.shape[-1])
    outer = (amax.float() / float(denominator)).reshape(-1)
    rows_per_expert = flat.shape[0] // outer.numel()
    out = torch.zeros(flat.shape[0], flat.shape[1] * 2)
    for r in range(flat.shape[0]):
        for c in range(out.shape[1]):
            nibble = (int(flat[r, c // 2]) >> (4 * (c % 2))) & 15
            value = E2M1[nibble & 7] * (-1.0 if nibble & 8 else 1.0)
            out[r, c] = value * float(steps[r, c // block]) * float(outer[r // rows_per_expert])
    return out.reshape(*packed.shape[:-1], -1)


def naive_fake_quant(x, spec, amax=None):
    """Block-by-block reference of the simulated activation quantizer."""
    out = torch.zeros_like(x, dtype=torch.float32)
    for r in range(x.shape[0]):
        row = x[r].float()
        outer = float(row.abs().max() if amax is None else amax) / (6.0 * 448.0)
        for start in range(0, row.numel(), spec.block):
            chunk = row[start:start + spec.block]
            peak = float(chunk.abs().max())
            if peak == 0:
                continue
            if spec.scheme == "mxfp8":
                step = 2.0 ** (math.floor(math.log2(peak)) - 8)
                q = (chunk / step).clamp(-448, 448).to(torch.float8_e4m3fn).float()
            else:
                step = float(torch.tensor(peak / 6.0 / outer).clamp(max=448).to(torch.float8_e4m3fn).float()) * outer
                q = torch.tensor([
                    math.copysign(min(E2M1, key=lambda v: (abs(v - min(abs(float(e)) / step, 6.0)), E2M1.index(v) % 2)), float(e))
                    for e in chunk
                ])
            out[r, start:start + spec.block] = q * step
    return out


class QuantLoaderTests(unittest.TestCase):
    def setUp(self):
        self.g = torch.Generator().manual_seed(0)

    def randn(self, *shape, scale=0.05):
        return torch.randn(*shape, generator=self.g) * scale

    def test_trust_remote_code_is_always_false(self):
        seen = {}

        def loader(path, **kwargs):
            seen.update(kwargs, path=path)
            return "model"

        self.assertEqual(ql.safe_from_pretrained(loader, "ckpt", dtype="bfloat16"), "model")
        self.assertIs(seen["trust_remote_code"], False)
        for call in (lambda: ql.safe_from_pretrained(loader, "ckpt", trust_remote_code=True),
                     lambda: ql.load_native("ckpt", trust_remote_code=True)):
            with self.assertRaises(UnsafeArtifactError):
                call()
        if not ql.native_kernels_available():
            with self.assertRaises(ql.NativeLoaderUnavailable):
                ql.load_native("ckpt")
        self.assertNotIn("trust_remote_code=True", inspect.getsource(ql))

    def test_nvfp4_block16_dequantization_is_exact(self):
        # Hand-built: bytes 0x21 -> (0.5, 1.0), 0xF9 -> (-0.5, -6.0); step 2.0; outer 5376 / 2688 = 2.
        packed = torch.tensor([[[0x21, 0xF9]]], dtype=torch.uint8)
        scale = torch.tensor([[[2.0]]]).to(torch.float8_e4m3fn)
        hand = ql.dequantize_nvfp4(packed, scale, torch.tensor([5376.0]), torch.tensor(2688.0), block=4)
        self.assertEqual(hand.dtype, torch.float32)
        self.assertEqual(hand.flatten().tolist(), [2.0, 4.0, -2.0, -24.0])
        weight = self.randn(4, 6, 32)
        weight[1] *= 20  # per-expert outer scales differ
        q = ql.quantize_nvfp4(weight)
        self.assertEqual((q["weight"].dtype, tuple(q["weight"].shape)), (torch.uint8, (4, 6, 16)))
        self.assertEqual((q["scale"].dtype, tuple(q["scale"].shape)), (torch.float8_e4m3fn, (4, 6, 2)))
        self.assertEqual(float(q["outer_scale_denominator"]), 6 * 448)
        decoded = ql.dequantize_nvfp4(q["weight"], q["scale"], q["amax"], q["outer_scale_denominator"])
        torch.testing.assert_close(
            decoded, naive_nvfp4(q["weight"], q["scale"], q["amax"], q["outer_scale_denominator"], 16),
            rtol=0, atol=0)
        peak = weight.reshape(4, 6, 2, 16).abs().amax(-1).repeat_interleave(16, -1)
        self.assertTrue(bool(((decoded - weight).abs() <= 0.25 * peak).all()))
        self.assertLess(float((decoded - weight).norm() / weight.norm()), 0.12)
        with self.assertRaisesRegex(ValueError, "does not cover"):
            ql.dequantize_nvfp4(q["weight"], q["scale"][..., :1], q["amax"], q["outer_scale_denominator"])

    def test_mxfp8_block32_dequantization_is_exact(self):
        weight = self.randn(3, 4, 64)
        weight[2, :, 32:] *= 300  # blocks carry independent power-of-two scales
        q = ql.quantize_mxfp8(weight)
        self.assertEqual((q["weight"].dtype, tuple(q["weight"].shape)), (torch.float8_e4m3fn, (3, 4, 64)))
        self.assertEqual((q["scale"].dtype, tuple(q["scale"].shape)), (torch.uint8, (3, 4, 2)))
        decoded = ql.dequantize_mxfp8(q["weight"], q["scale"])
        reference = torch.zeros_like(weight)
        for index in torch.cartesian_prod(torch.arange(3), torch.arange(4), torch.arange(64)).tolist():
            e, r, c = index
            reference[e, r, c] = float(q["weight"][e, r, c].float()) * 2.0 ** (int(q["scale"][e, r, c // 32]) - 127)
        torch.testing.assert_close(decoded, reference, rtol=0, atol=0)
        # E4M3 keeps 3 mantissa bits; MX elements above 448 steps saturate; tiny ones go subnormal.
        peak = weight.reshape(3, 4, 2, 32).abs().amax(-1).repeat_interleave(32, -1)
        self.assertTrue(bool(((decoded - weight).abs() <= weight.abs() / 8 + peak * 2.0**-17).all()))
        self.assertLess(float((decoded - weight).norm() / weight.norm()), 0.05)
        as_bytes = ql.dequantize_mxfp8(q["weight"].view(torch.uint8), torch.exp2(q["scale"].float() - 127))
        torch.testing.assert_close(as_bytes, decoded, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "E4M3"):
            ql.dequantize_mxfp8(weight, q["scale"])

    def test_simulated_blockwise_activation_quantization(self):
        # NVFP4, calibrated amax 2688 -> outer 1, block peak 6 -> step 1: lattice rounding, ties to even.
        x = torch.zeros(1, 16)
        x[0, :9] = torch.tensor([6.0, 3.0, 1.5, 0.2, 0.3, 5.0, 2.5, 3.5, -0.75])
        out = ql.fake_quant_activation(x, ql.NVFP4, amax=2688.0)
        self.assertEqual(out[0, :9].tolist(), [6.0, 3.0, 1.5, 0.0, 0.5, 4.0, 2.0, 4.0, -1.0])
        # MXFP8, block peak < 2 -> step 2**-8: E4M3 keeps 3 mantissa bits, ties to even.
        y = torch.zeros(1, 32)
        y[0, :4] = torch.tensor([1.0, 0.5, 1.0625, 1.1875])
        self.assertEqual(ql.fake_quant_activation(y, ql.MXFP8)[0, :4].tolist(), [1.0, 0.5, 1.0, 1.25])
        acts = self.randn(5, 64, scale=3.0)
        acts[3] = 0  # all-zero rows must not produce NaNs
        for spec, amax in ((ql.NVFP4, None), (ql.NVFP4, 40.0), (ql.MXFP8, None)):
            got = ql.fake_quant_activation(acts, spec, amax=amax)
            self.assertEqual(got.dtype, torch.float32)
            torch.testing.assert_close(got, naive_fake_quant(acts, spec, amax), rtol=1e-6, atol=1e-7)
            peak = acts.reshape(5, -1, spec.block).abs().amax(-1).repeat_interleave(spec.block, -1)
            bound = 0.25 * peak if spec.scheme == "nvfp4" else peak / 8  # MX saturates above 448 steps
            self.assertTrue(bool(((got - acts).abs() <= bound + 1e-9).all()))
        once = ql.fake_quant_activation(acts, ql.MXFP8)
        torch.testing.assert_close(ql.fake_quant_activation(once, ql.MXFP8), once, rtol=0, atol=0)
        torch.testing.assert_close(ql.fake_quant_activation(acts, ql.UNQUANTIZED), acts)
        with self.assertRaisesRegex(ValueError, "multiple of block"):
            ql.fake_quant_activation(acts[:, :40], ql.MXFP8)

    def packed_layer(self, scheme, experts=16, hidden=32, inner=32):
        encode = ql.quantize_nvfp4 if scheme == "nvfp4" else ql.quantize_mxfp8
        tensors = {}
        for name, shape in (("w13_weight", (experts, 2 * inner, hidden)), ("w2_weight", (experts, hidden, inner))):
            for suffix, value in encode(self.randn(*shape, scale=0.2)).items():
                tensors[name if suffix == "weight" else f"{name}_{suffix}"] = value
        return tensors

    def test_active_top8_expert_forward_matches_dense_fp32_reference(self):
        tokens, k = 5, 8
        for scheme, spec in (("nvfp4", ql.NVFP4), ("mxfp8", ql.MXFP8)):
            experts = ql.PackedExperts(self.packed_layer(scheme), input_amax={"w13_weight": 9.0})
            self.assertEqual((experts.spec("w13_weight"), experts.spec("w2_weight")), (spec, spec))
            x = self.randn(tokens, 32, scale=2.0)
            weights, ids = torch.softmax(self.randn(tokens, 16, scale=1.0), -1).topk(k, dim=-1)
            decoded = []
            original = experts.dequantize
            experts.dequantize = lambda name, ids=None: (decoded.append((name, tuple(ids))), original(name, ids))[1]
            got = experts.forward_active(x, ids, weights)
            experts.dequantize = original
            self.assertEqual(got.dtype, torch.float32)
            self.assertEqual({e for _, group in decoded for e in group}, set(ids.unique().tolist()))
            self.assertTrue(all(len(group) == 1 for _, group in decoded))
            # Dense reference: every expert dequantized, per-token loops.
            w13, w2 = experts.dequantize("w13_weight"), experts.dequantize("w2_weight")
            self.assertEqual(tuple(w13.shape), (16, 64, 32))
            want = torch.zeros(tokens, 32)
            for t in range(tokens):
                xin = naive_fake_quant(x[t:t + 1], spec, 9.0 if scheme == "nvfp4" else None)[0]
                for slot in range(k):
                    e = int(ids[t, slot])
                    gate, up = (w13[e] @ xin).chunk(2)
                    hidden = naive_fake_quant((F.silu(gate) * up)[None], spec)[0]
                    want[t] += float(weights[t, slot]) * (w2[e] @ hidden)
            torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
            # A single token touches exactly its top-8 experts.
            decoded.clear()
            experts.dequantize = lambda name, ids=None: (decoded.append((name, tuple(ids))), original(name, ids))[1]
            experts.forward_active(x[:1], ids[:1], weights[:1])
            experts.dequantize = original
            self.assertEqual(len({e for name, group in decoded for e in group if name == "w13_weight"}), 8)
            # Activation quantization is part of the result, not a no-op.
            plain = experts.forward_active(x, ids, weights, quantize_inputs=False)
            self.assertGreater(float((plain - got).abs().max()), 0)

    def test_heterogeneous_checkpoint_loads_packed_per_layer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tensors = {}
            for layer, scheme in ((0, "nvfp4"), (20, "mxfp8")):
                for key, value in self.packed_layer(scheme, experts=4).items():
                    tensors[f"layers.{layer}.mlp.experts.{key}"] = value
            tensors["layers.0.mlp.gate.weight"] = self.randn(4, 32).to(torch.bfloat16)
            save_file(tensors, root / "model.safetensors")
            low = ql.load_packed_experts(root, "layers.0.mlp.")
            high = ql.load_packed_experts(root, "layers.20.mlp.")
            self.assertEqual((low.spec(), high.spec()), (ql.NVFP4, ql.MXFP8))
            self.assertEqual((low.spec().block, high.spec().block), (16, 32))
            self.assertEqual(low.tensors["w13_weight"].dtype, torch.uint8)  # stays packed
            self.assertIn("w13_weight_outer_scale_denominator", low.tensors)
            self.assertEqual(tuple(high.dequantize("w2_weight", [1, 3]).shape), (2, 32, 32))
            torch.testing.assert_close(low.dequantize("w13_weight", [2])[0], low.dequantize("w13_weight")[2])
            with self.assertRaises(KeyError):
                ql.load_packed_experts(root, "layers.9.mlp.")
            self.assertEqual(ql.infer_quant_spec({"w": self.randn(2, 2)}, "w"), ql.UNQUANTIZED)

    def test_memory_layout_and_on_demand_mtp(self):
        layout = ql.MemoryLayout(gpu="cuda:0")
        self.assertEqual(layout.device_for("embed.weight"), "cpu")
        self.assertEqual(layout.device_for("unembed.weight"), "cuda:0")
        self.assertEqual(layout.device_for("layers.3.attn.wq_du"), "cuda:0")
        self.assertIsNone(layout.device_for("visual.blocks.0.weight"))
        self.assertIsNone(layout.device_for("mtp.head.weight"))
        model = SimpleNamespace(embed=torch.nn.Embedding(8, 4), unembed=torch.nn.Linear(4, 8), visual=object(), mtp=None)
        ql.apply_memory_layout(model, ql.MemoryLayout(gpu="cpu"))
        self.assertIsNone(model.visual)
        self.assertEqual(model.embed.weight.device.type, "cpu")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_file({
                "embed.weight": torch.zeros(64, 16, dtype=torch.bfloat16),
                "unembed.weight": torch.zeros(64, 16, dtype=torch.bfloat16),
                "visual.patch.weight": torch.zeros(10, 10),
                "layers.0.experts.w13_weight": torch.zeros(2, 4, 8, dtype=torch.uint8),
                "layers.0.attn.wq_du": torch.zeros(16, 16, dtype=torch.bfloat16),
            }, root / "model.safetensors")
            save_file({"mtp.head.weight": torch.ones(32, 16)}, root / "mtp.safetensors")
            size = ql.checkpoint_footprint(root)
            self.assertAlmostEqual(size["embed_gib"] * ql.GIB, 64 * 16 * 2)
            self.assertAlmostEqual(size["unembed_gib"] * ql.GIB, 64 * 16 * 2)
            self.assertAlmostEqual(size["visual_gib"] * ql.GIB, 400)
            self.assertAlmostEqual(size["base_gib"] * ql.GIB, 64 + 16 * 16 * 2)
            self.assertAlmostEqual(size["mtp_gib"] * ql.GIB, 32 * 16 * 4)
            with ql.mtp_on_demand(model, root / "mtp.safetensors") as state:
                self.assertTrue(state["loaded"])
                self.assertIs(model.mtp, state["tensors"])
                self.assertEqual(float(model.mtp["mtp.head.weight"].sum()), 512.0)
                self.assertAlmostEqual(state["mtp_gib"], size["mtp_gib"])
                with self.assertRaisesRegex(RuntimeError, "already resident"):
                    with ql.mtp_on_demand(model, root / "mtp.safetensors"):
                        pass
            self.assertIsNone(model.mtp)
            self.assertFalse(state["loaded"] or state["tensors"])
            with self.assertRaises(KeyError):
                with ql.mtp_on_demand(model, root / "mtp.safetensors"):
                    raise KeyError("specguard failed")
            self.assertIsNone(model.mtp)  # unloaded on error too
            for bad in ("mtp.pkl", "mtp.pt"):
                with self.assertRaises(UnsafeArtifactError):
                    with ql.mtp_on_demand(model, root / bad):
                        pass

    def test_preflight_headroom_report(self):
        required = {"base_weights_gib", "unembed_gib", "mtp_gib", "sparse_delta_gib", "kv_headroom_gib",
                    "mem_available_gib", "prefill_tok_s", "decode_tok_s"}
        weights = dict(base_weights_gib=16.44, unembed_gib=0.86, mtp_gib=0.6, sparse_delta_gib=1.27)
        report = ql.preflight_report(**weights, hardware="rtx5090", mem_available=16.5,
                                     prefill_tok_s=1800.0, decode_tok_s=42.0)
        self.assertLessEqual(required, set(report))
        self.assertAlmostEqual(report["kv_headroom_gib"], 32.0 - 16.44 - 0.86 - 1.27)
        self.assertTrue(report["headroom_ok"] and report["ram_ok"])
        self.assertEqual(report["kv_headroom_source"], "estimated")
        self.assertAlmostEqual(report["estimated_headroom_by_hardware"]["h100"], 80.0 - 18.57)
        self.assertAlmostEqual(report["estimated_headroom_by_hardware"]["h200"], 141.0 - 18.57)
        resident = ql.preflight_report(**weights, mtp_resident=True, mem_available=16.5)
        self.assertAlmostEqual(resident["kv_headroom_gib"], report["kv_headroom_gib"] - 0.6)
        measured = ql.preflight_report(**weights, vram_free_gib=4.5, mem_available=10.0)
        self.assertEqual((measured["kv_headroom_source"], measured["headroom_ok"], measured["ram_ok"]),
                         ("measured", True, False))
        sequential = ql.preflight_report(**weights, vram_free_gib=4.5, mode="sequential_path_b", mem_available=13.0)
        self.assertEqual((sequential["required_headroom_gib"], sequential["headroom_ok"]), (5.0, False))
        self.assertEqual(ql.preflight_report(**weights, hardware="h200", mem_available=64.0)["vram_total_gib"], 141.0)
        with self.assertRaises(ValueError):
            ql.preflight_report(**weights, mode="unknown")
        live = ql.preflight_report(**weights)
        self.assertTrue(live["mem_available_gib"] is None or live["mem_available_gib"] > 0)
        self.assertGreater(ql.measure_tok_s(lambda: 128), 0)
        with tempfile.TemporaryDirectory() as tmp:
            path = ql.write_preflight(tmp, report)
            self.assertEqual(path, Path(tmp) / "dynamic" / "preflight.json")
            self.assertLessEqual(required, set(json.loads(path.read_text())))


if __name__ == "__main__":
    unittest.main()
