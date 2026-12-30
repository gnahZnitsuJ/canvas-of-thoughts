"""High-level workflow helpers used by the main model CLI entrypoint."""

import cProfile
import hashlib
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter

import nengo_ocl
import nengo_spa as spa
import numpy as np
from gensim.models import Word2Vec
from nltk.corpus import reuters

import components.net_comp as nc
from architecture.variants import DEFAULT_ARCHITECTURE_NAME
from app.args import BENCHMARK_MODE_MAP, resolve_workflow
from app.shell import (
    launch_interactive_prompt,
    launch_runtime_shell,
    run_demo_predictions,
)
from components.runtime import (
    ModelRuntime,
    TRAINING_SEMANTICS_VERSION,
    build_architecture_signature,
    compare_architecture_signatures,
    format_architecture_comparison,
    inspect_checkpoint_metadata,
)
from config import cache_defaults, data_defaults, model_defaults
from config.runtime_defaults import DEFAULT_STEP_TIME_SECONDS
from utils import seed_vocab
from utils.build_config import (
    DEFAULT_COMPILE_PROFILE_NAME,
    DEFAULT_LEARNED_INIT_MODE,
    DEFAULT_LEARNED_INIT_SEED,
    compile_profile_scope,
    resolve_compile_profile,
)
from utils.calibration import calibrate_token_duration
from utils.decoder_cache import (
    create_decoder_cache,
    format_decoder_cache_summary,
    inspect_decoder_cache,
    make_backend_build_model,
)
from utils.eval import evaluate_model
from utils.input import make_unitary
from utils.opencl import print_opencl_selection, select_opencl_device
from utils.probes import DEFAULT_PROBE_MODE
from utils.processing import WordsToSPAVocab
from utils.runtime_profile import (
    default_runtime_profile,
    load_runtime_profile,
    save_runtime_profile,
)
from utils.telemetry import (
    environment_telemetry,
    evaluation_invocation_estimate,
    network_telemetry,
    operator_telemetry,
    save_telemetry,
    training_invocation_estimate,
)
from utils.tokenization import build_tokenizer
from utils.train_partition import multiple_data_partition

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
DATASET_REGISTRY = {"reuters": reuters}
DATASETS = tuple(DATASET_REGISTRY[name] for name in data_defaults.DATASET_NAMES)
COMPILE_PROFILE_ENV_VARS = (
    "PYOPENCL_NO_CACHE",
    "PYOPENCL_COMPILER_OUTPUT",
    "PYOPENCL_BUILD_OPTIONS",
    "PYOPENCL_CTX",
    "CANVAS_OPENCL_PLATFORM_INDEX",
    "CANVAS_OPENCL_DEVICE_INDEX",
)


@dataclass(frozen=True)
class CompiledRun:
    """Artifacts that belong to one compiled model runtime."""

    runtime: object
    model_result: object
    opencl_selection: dict
    compile_profile: dict
    compile_fingerprint: dict
    decoder_cache: dict | None = None

    @property
    def platform(self):
        return self.opencl_selection["platform"]

    @property
    def device(self):
        return self.opencl_selection["device"]


@dataclass(frozen=True)
class RunTelemetryContext:
    """Inputs needed to describe one normal runtime execution."""

    compiled: CompiledRun
    timings: dict
    train_test: object
    max_examples: int
    training_invocations_before: dict
    training_invocations_after: dict
    evaluation_invocations_after: dict
    evaluation_result: object = None
    calibration_result: object = None


def print_timing(label, elapsed):
    """Print one timing line using the same alignment as the rest of the CLI."""
    print(f"{label + ':':<23}{elapsed:.3f} sec")


def invocation_delta(after, before):
    """Compute per-phase deltas from cumulative runtime invocation counters."""
    return {key: after[key] - before[key] for key in after}


def _seed_vocab_path(tokenizer, training_sequences):
    """Key vector caches by tokenizer, corpus tokens, and initializer settings."""
    digest = hashlib.sha256()
    digest.update(data_defaults.SEED_VOCAB_PROFILE.encode("ascii"))
    digest.update(b"\0")
    digest.update(tokenizer.fingerprint().encode("ascii"))
    for value in (
        model_defaults.VOCAB_DIMENSIONS,
        model_defaults.CONTEXT_LENGTH,
        data_defaults.SEED_VOCAB_EPOCHS,
        model_defaults.MODEL_SEED,
    ):
        digest.update(str(value).encode("ascii"))
        digest.update(b"\0")
    for sequence in training_sequences:
        for token in sequence:
            encoded = token.encode("utf-8")
            digest.update(len(encoded).to_bytes(4, "big"))
            digest.update(encoded)
        digest.update(b"\xff")
    fingerprint = digest.hexdigest()[:16]
    return BASE_DIR / "utils" / f"seed_vocab.{fingerprint}.model"


def load_seed_vocab_model(tokenizer, training_sequences):
    """Load or generate vectors for one fitted tokenizer and corpus partition."""
    seed_vocab_path = _seed_vocab_path(tokenizer, training_sequences)
    if seed_vocab_path.is_file():
        print(f"Seed vocabulary cache exists: {seed_vocab_path.name}")
        return Word2Vec.load(str(seed_vocab_path))

    print(f"Generating seed vocabulary cache: {seed_vocab_path.name}")
    return seed_vocab.generate_seed_vocab(
        training_sequences,
        output_path=seed_vocab_path,
    )


def build_train_test(
    timings,
    tokenizer_name=None,
    tokenizer_normalization=None,
    tokenizer_vocab_size=None,
    tokenizer_max_subword_length=None,
):
    """Partition datasets into train/test sequences and record partition time."""
    start = perf_counter()
    tokenizer = build_tokenizer(
        (
            data_defaults.TOKENIZER_NAME
            if tokenizer_name is None
            else tokenizer_name
        ),
        normalization=(
            data_defaults.TOKENIZER_NORMALIZATION
            if tokenizer_normalization is None
            else tokenizer_normalization
        ),
        vocab_size=(
            data_defaults.TOKENIZER_VOCAB_SIZE
            if tokenizer_vocab_size is None
            else tokenizer_vocab_size
        ),
        max_subword_length=(
            data_defaults.TOKENIZER_MAX_SUBWORD_LENGTH
            if tokenizer_max_subword_length is None
            else tokenizer_max_subword_length
        ),
    )
    try:
        train_test = multiple_data_partition(
            DATASETS,
            training_restriction=data_defaults.TRAINING_DOCUMENT_LIMIT,
            testing_restriction=data_defaults.TESTING_DOCUMENT_LIMIT,
            tokenizer=tokenizer,
        )
    except LookupError as exc:
        install_command = subprocess.list2cmdline(
            [sys.executable, "-m", "nltk.downloader", "reuters"]
        )
        raise RuntimeError(
            "The configured NLTK Reuters corpus is unavailable. Install it with "
            f"'{install_command}', then retry."
        ) from exc
    timings["Data partition"] = perf_counter() - start
    return train_test


def build_model_vocab(seed_vocab_model, vocab, timings):
    """Construct the SPA vocabulary used by the Nengo model for this run."""
    spa_vocab = WordsToSPAVocab(vocab)

    seed_vocab_vectors = {
        spa_key: seed_vocab_model.wv.get_vector(raw_token)
        for raw_token, spa_key in zip(vocab, spa_vocab)
        if raw_token not in (data_defaults.PAD_TOKEN, data_defaults.UNKNOWN_TOKEN)
    }

    # Seed the runtime vocabulary from the Word2Vec model, then add the
    # special vectors the architecture expects explicitly.
    start = perf_counter()
    model_vocab = spa.Vocabulary(
        dimensions=model_defaults.VOCAB_DIMENSIONS,
        strict=data_defaults.STRICT_VOCAB,
        pointer_gen=None,
        max_similarity=model_defaults.VOCAB_MAX_SIMILARITY,
    )
    # POS participates in context binding and the exact checkpoint fingerprint.
    # A private stream keeps unrelated NumPy draws from changing either one.
    pos_vec = make_unitary(
        dim=model_defaults.VOCAB_DIMENSIONS,
        rng=np.random.RandomState(model_defaults.MODEL_SEED),
    )
    model_vocab.add("POS", pos_vec)

    for key, pointer in seed_vocab_vectors.items():
        model_vocab.add(key=key, p=pointer)

    # Unknown input must not mutate a live SPA vocabulary with a fresh random
    # pointer.  A deterministic unit vector gives every tokenizer the same
    # explicit fallback semantics while remaining distinct from zero padding.
    unknown_rng = np.random.default_rng(model_defaults.MODEL_SEED)
    unknown_pointer = unknown_rng.normal(size=model_defaults.VOCAB_DIMENSIONS)
    unknown_pointer /= np.linalg.norm(unknown_pointer)
    model_vocab.add(key=data_defaults.UNKNOWN_TOKEN, p=unknown_pointer)

    model_vocab.add(
        key=data_defaults.PAD_TOKEN,
        p=np.zeros(model_defaults.VOCAB_DIMENSIONS),
    )
    timings["Vocabulary build"] = perf_counter() - start
    return model_vocab


def load_requested_runtime_profile(use_runtime_profile):
    """Load the optional local runtime profile when requested by the user."""
    if not use_runtime_profile:
        return None

    profile = load_runtime_profile(BASE_DIR)
    if profile is None:
        print("\nRuntime profile requested, but model/config/runtime_profile.json was not found.")
        return None

    print("\nLoaded runtime profile from model/config/runtime_profile.json")
    return profile


def resolve_training_configuration(args, runtime_profile=None):
    """Resolve training mode and token-duration defaults from CLI/profile."""
    profile_training = runtime_profile.get("training", {}) if runtime_profile else {}
    profile_runtime = runtime_profile.get("runtime", {}) if runtime_profile else {}

    step_time = float(
        profile_runtime.get("default_step_time", DEFAULT_STEP_TIME_SECONDS)
    )
    training_mode = args.train_mode.replace("-", "_")

    if args.token_duration is not None:
        token_duration = float(args.token_duration)
        token_duration_source = "cli"
    elif runtime_profile is not None and profile_training.get("token_duration") is not None:
        token_duration = float(profile_training["token_duration"])
        token_duration_source = profile_training.get("token_duration_source", "profile")
    else:
        token_duration = step_time
        token_duration_source = "default"

    return {
        "training_mode": training_mode,
        "token_duration": token_duration,
        "token_duration_source": token_duration_source,
        "step_time": step_time,
    }


def compile_profile_artifact_path():
    """Local path for an optional simulator-construction cProfile artifact."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    return RESULTS_DIR / f"compile_profile_{timestamp}.prof"


def compile_profile_environment():
    """Capture environment fields that often affect OpenCL build behavior."""
    return {
        name: os.getenv(name)
        for name in COMPILE_PROFILE_ENV_VARS
    }


def build_model_result(
    model_vocab,
    timings,
    *,
    probe_mode=DEFAULT_PROBE_MODE,
    compile_profile_name=DEFAULT_COMPILE_PROFILE_NAME,
    learned_init_mode=DEFAULT_LEARNED_INIT_MODE,
    learned_init_seed=DEFAULT_LEARNED_INIT_SEED,
    architecture_name=DEFAULT_ARCHITECTURE_NAME,
):
    """Build the Python-side Nengo model without compiling a simulator."""
    compile_profile_config = resolve_compile_profile(compile_profile_name)

    start = perf_counter()
    with compile_profile_scope(compile_profile_config):
        model_result = nc.Model(
            sub_lengths=[1, model_defaults.CONTEXT_LENGTH],
            model_vocab=model_vocab,
            strict=data_defaults.STRICT_VOCAB,
            probe_mode=probe_mode,
            learned_init_mode=learned_init_mode,
            learned_init_seed=learned_init_seed,
            compile_profile_name=compile_profile_config["name"],
            compile_profile_settings=compile_profile_config["settings"],
            architecture_name=architecture_name,
        )
    timings["Model build"] = perf_counter() - start
    return model_result, compile_profile_config


def construct_simulator(model, context, profile_compile=False, build_model=None):
    """Construct the simulator, optionally wrapping the build in cProfile."""
    profile_output_path = None

    if profile_compile:
        profiler = cProfile.Profile()
        start = perf_counter()
        profiler.enable()
        try:
            simulator = nengo_ocl.Simulator(
                model,
                model=build_model,
                context=context,
                progress_bar=False,
            )
        finally:
            profiler.disable()
        simulator_construct_seconds = perf_counter() - start
        profile_output_path = compile_profile_artifact_path()
        profiler.dump_stats(str(profile_output_path))
        return simulator, simulator_construct_seconds, profile_output_path

    start = perf_counter()
    simulator = nengo_ocl.Simulator(
        model,
        model=build_model,
        context=context,
        progress_bar=False,
    )
    simulator_construct_seconds = perf_counter() - start
    return simulator, simulator_construct_seconds, profile_output_path


def run_first_run_warmup(simulator, step_time):
    """Separate first-step backend startup from constructor timing.

    We run one simulator step so kernel startup and lazy backend work can be
    measured explicitly, then reset back to the initial state before normal use.
    """
    run_steps = getattr(simulator, "run_steps", None)
    if callable(run_steps):
        run_steps(1)
    else:
        warmup_dt = float(getattr(simulator, "dt", step_time))
        simulator.run(warmup_dt)

    reset_method = getattr(simulator, "reset", None)
    if callable(reset_method):
        reset_method()


def make_compile_profile(
    backend,
    timings,
    first_run_warmup_enabled,
    profile_compile_enabled,
    profile_output_path,
    platform=None,
    device=None,
    compile_profile_name=DEFAULT_COMPILE_PROFILE_NAME,
    compile_profile_settings=None,
):
    """Assemble the compile-phase telemetry block for normal workflow runs."""
    return {
        "backend": backend,
        "model_build_seconds": timings.get("Model build"),
        "simulator_construct_seconds": timings.get("Simulator compile"),
        "first_run_warmup_seconds": timings.get("First-run warmup"),
        "first_run_warmup_enabled": first_run_warmup_enabled,
        "profile_compile_enabled": profile_compile_enabled,
        "profile_output_path": (
            str(profile_output_path)
            if profile_output_path is not None
            else None
        ),
        "opencl_platform": platform.name if platform is not None else None,
        "opencl_device": device.name if device is not None else None,
        "name": compile_profile_name,
        "settings": dict(compile_profile_settings or {}),
        "environment": compile_profile_environment(),
    }


def make_compile_fingerprint(
    model_result,
    compile_profile,
    *,
    opencl_selection=None,
    learned_init_mode=DEFAULT_LEARNED_INIT_MODE,
    learned_init_seed=DEFAULT_LEARNED_INIT_SEED,
    tokenizer=None,
):
    """Record the configuration that produced a compile result.

    This scaffolding is broader than checkpoint compatibility. It captures both
    architectural context and workflow/profile knobs so future comparisons do
    not accidentally mix unlike runs.
    """
    opencl_selection = opencl_selection or {}

    return {
        "backend": compile_profile["backend"],
        "opencl_platform": compile_profile["opencl_platform"],
        "opencl_device": compile_profile["opencl_device"],
        "opencl_platform_index": opencl_selection.get("platform_index"),
        "opencl_device_index": opencl_selection.get("device_index"),
        "rep_vocab_dim": model_defaults.VOCAB_DIMENSIONS,
        "context_length": model_defaults.CONTEXT_LENGTH,
        "strict_vocab": data_defaults.STRICT_VOCAB,
        "tokenizer": tokenizer.metadata() if tokenizer is not None else None,
        "sub_lengths": model_result.sub_lengths,
        "sub_lengths_mode": "legacy_deferred",
        "architecture_name": model_result.architecture_spec.name,
        "architecture_topology": model_result.architecture_topology_signature,
        "training_semantics_version": TRAINING_SEMANTICS_VERSION,
        "probe_mode": model_result.probe_mode,
        "learned_init_mode": learned_init_mode,
        "learned_init_seed": learned_init_seed,
        "compile_profile": {
            "name": compile_profile["name"],
            "settings": dict(compile_profile.get("settings", {})),
            "first_run_warmup_enabled": compile_profile[
                "first_run_warmup_enabled"
            ],
            "profile_compile_enabled": compile_profile[
                "profile_compile_enabled"
            ],
        },
        "environment": dict(compile_profile["environment"]),
    }


def build_runtime(
    model_vocab,
    timings,
    tokenizer=None,
    opencl_platform_index=None,
    opencl_device_index=None,
    step_time=DEFAULT_STEP_TIME_SECONDS,
    first_run_warmup=False,
    profile_compile=False,
    probe_mode=DEFAULT_PROBE_MODE,
    compile_profile_name=DEFAULT_COMPILE_PROFILE_NAME,
    learned_init_mode=DEFAULT_LEARNED_INIT_MODE,
    learned_init_seed=DEFAULT_LEARNED_INIT_SEED,
    architecture_name=DEFAULT_ARCHITECTURE_NAME,
    decoder_cache_mode=cache_defaults.DEFAULT_DECODER_CACHE_MODE,
):
    """Build the model, select an OpenCL device, and compile the simulator."""
    model_result, compile_profile_config = build_model_result(
        model_vocab,
        timings,
        probe_mode=probe_mode,
        compile_profile_name=compile_profile_name,
        learned_init_mode=learned_init_mode,
        learned_init_seed=learned_init_seed,
        architecture_name=architecture_name,
    )

    opencl_selection = select_opencl_device(
        platform_index=opencl_platform_index,
        device_index=opencl_device_index,
    )
    print_opencl_selection(opencl_selection)
    platform = opencl_selection["platform"]
    device = opencl_selection["device"]
    context = opencl_selection["context"]

    decoder_cache = create_decoder_cache(
        decoder_cache_mode,
        learning_connections=model_result.learning_connections,
        learning_connection_metadata=model_result.learning_connection_metadata,
    )
    build_model = make_backend_build_model("nengo_ocl", decoder_cache)

    sim, simulator_construct_seconds, profile_output_path = construct_simulator(
        model_result.model,
        context,
        profile_compile=profile_compile,
        build_model=build_model,
    )
    timings["Simulator compile"] = simulator_construct_seconds
    decoder_cache.finalize_after_build()
    decoder_cache_telemetry = decoder_cache.telemetry()
    print("\n" + format_decoder_cache_summary(decoder_cache_telemetry))

    if first_run_warmup:
        warmup_start = perf_counter()
        run_first_run_warmup(sim, step_time)
        timings["First-run warmup"] = perf_counter() - warmup_start

    runtime = ModelRuntime(
        model_result,
        sim,
        model_vocab,
        tokenizer=tokenizer,
        step_time=step_time,
    )
    compile_profile = make_compile_profile(
        backend="nengo_ocl",
        timings=timings,
        first_run_warmup_enabled=first_run_warmup,
        profile_compile_enabled=profile_compile,
        profile_output_path=profile_output_path,
        platform=platform,
        device=device,
        compile_profile_name=compile_profile_config["name"],
        compile_profile_settings=compile_profile_config["settings"],
    )
    compile_fingerprint = make_compile_fingerprint(
        model_result,
        compile_profile,
        opencl_selection=opencl_selection,
        learned_init_mode=learned_init_mode,
        learned_init_seed=learned_init_seed,
        tokenizer=tokenizer,
    )
    runtime.set_compile_fingerprint(compile_fingerprint)
    return CompiledRun(
        runtime=runtime,
        model_result=model_result,
        opencl_selection=opencl_selection,
        compile_profile=compile_profile,
        compile_fingerprint=compile_fingerprint,
        decoder_cache=decoder_cache_telemetry,
    )


def print_dry_run_summary(args, workflow, training_config):
    """Report the resolved workflow plan without building the model."""
    print("\nDry run summary:\n")
    print(f"workflow:                {workflow}")
    print(f"architecture:            {args.architecture}")
    print(f"tokenizer:               {args.tokenizer}")
    print(f"tokenizer normalization: {args.tokenizer_normalization}")
    print(f"tokenizer vocab size:    {args.tokenizer_vocab_size}")
    print(f"max subword length:      {args.tokenizer_max_subword_length}")
    print(f"checkpoint path:         {args.checkpoint_path}")
    print(f"compile profile:         {args.compile_profile}")
    print(f"learned init mode:       {args.learned_init_mode}")
    print(f"learned init seed:       {args.learned_init_seed}")
    print(f"decoder cache mode:      {args.decoder_cache_mode}")
    print(f"probe mode:              {args.probe_mode}")
    print(f"telemetry enabled:       {not args.no_telemetry}")
    print(f"training mode:           {training_config['training_mode']}")
    print(f"token duration:          {training_config['token_duration']:.6f} sec")
    print(f"token duration source:   {training_config['token_duration_source']}")
    print(f"step time:               {training_config['step_time']:.6f} sec")
    print(f"first-run warmup:        {args.first_run_warmup}")
    print(f"profile compile:         {args.profile_compile}")


def load_checkpoint_metadata(checkpoint_path):
    """Load checkpoint metadata for inspection-oriented workflows."""
    return inspect_checkpoint_metadata(checkpoint_path)


def print_checkpoint_metadata(checkpoint_path, full_path, metadata):
    """Render checkpoint metadata in a readable console summary."""
    print("\nCheckpoint inspection:\n")
    print(f"requested path:          {checkpoint_path}")
    print(f"resolved path:           {full_path}")
    print(f"timestamp:               {metadata.get('timestamp')}")

    architecture = metadata.get("architecture", {})
    compile_fingerprint = metadata.get("compile_fingerprint", {})
    compile_profile = compile_fingerprint.get("compile_profile", {})

    print(f"training semantics:      {architecture.get('training_semantics_version')}")
    print(f"vocab dim:               {architecture.get('vocab_dim')}")
    tokenizer = architecture.get("tokenizer") or {}
    print(f"tokenizer:               {tokenizer.get('name')}")
    print(f"tokenizer fingerprint:   {tokenizer.get('fingerprint')}")
    print(f"vocabulary fingerprint:  {architecture.get('vocabulary_fingerprint')}")
    print(f"context length:          {compile_fingerprint.get('context_length')}")
    print(f"sub_lengths:             {architecture.get('sub_lengths')}")
    print(f"probe mode:              {compile_fingerprint.get('probe_mode')}")
    print(f"compile profile:         {compile_profile.get('name')}")
    print(f"compile settings:        {compile_profile.get('settings')}")
    print(f"learned init mode:       {architecture.get('learned_init_mode')}")
    print(f"learned init seed:       {architecture.get('learned_init_seed')}")
    print(f"backend:                 {compile_fingerprint.get('backend')}")
    print(f"OpenCL platform:         {compile_fingerprint.get('opencl_platform')}")
    print(f"OpenCL device:           {compile_fingerprint.get('opencl_device')}")


def compare_architecture_to_checkpoint(
    model_result,
    model_vocab,
    step_time,
    compile_fingerprint,
    checkpoint_metadata,
    tokenizer=None,
):
    """Compare the current no-compile build signature against checkpoint metadata."""
    current_architecture = build_architecture_signature(
        model_result,
        model_vocab,
        step_time,
        compile_fingerprint=compile_fingerprint,
        tokenizer_metadata=(tokenizer.metadata() if tokenizer is not None else None),
    )
    saved_architecture = checkpoint_metadata.get("architecture", {})
    return compare_architecture_signatures(saved_architecture, current_architecture)


def print_architecture_comparison(comparison):
    """Report whether the current build matches checkpoint architecture metadata."""
    print("\n" + format_architecture_comparison(comparison))


def save_build_only_telemetry(
    model_result,
    model_vocab,
    timings,
    training_config,
    compile_profile_name,
    compile_profile_settings,
    learned_init_mode,
    learned_init_seed,
    tokenizer=None,
    checkpoint_comparison=None,
):
    """Persist telemetry for build-only runs that stop before simulator compile."""
    compile_profile = make_compile_profile(
        backend="not_compiled",
        timings=timings,
        first_run_warmup_enabled=False,
        profile_compile_enabled=False,
        profile_output_path=None,
        platform=None,
        device=None,
        compile_profile_name=compile_profile_name,
        compile_profile_settings=compile_profile_settings,
    )
    compile_fingerprint = make_compile_fingerprint(
        model_result,
        compile_profile,
        learned_init_mode=learned_init_mode,
        learned_init_seed=learned_init_seed,
        tokenizer=tokenizer,
    )

    payload = {
        "kind": "model_build_only",
        "environment": environment_telemetry(),
        "parameters": {
            "architecture_name": model_result.architecture_spec.name,
            "sub_lengths": model_result.sub_lengths,
            "sub_lengths_mode": "legacy_deferred",
            "context_length": model_defaults.CONTEXT_LENGTH,
            "rep_vocab_dim": model_defaults.VOCAB_DIMENSIONS,
            "probe_mode": model_result.probe_mode,
            "active_context_path": "root_context_module",
            "tokenizer": tokenizer.metadata() if tokenizer is not None else None,
            **training_config,
        },
        "probes": {
            "mode": model_result.probe_mode,
            "created_labels": model_result.created_probe_labels,
            "skipped_labels": model_result.skipped_probe_labels,
        },
        "timings_seconds": timings,
        "compile_profile": compile_profile,
        "compile_fingerprint": compile_fingerprint,
        "complexity": {
            "network": network_telemetry(model_result.model),
        },
        "architecture_signature": build_architecture_signature(
            model_result,
            model_vocab,
            training_config["step_time"],
            compile_fingerprint=compile_fingerprint,
            tokenizer_metadata=(
                tokenizer.metadata() if tokenizer is not None else None
            ),
        ),
    }
    if checkpoint_comparison is not None:
        payload["checkpoint_comparison"] = checkpoint_comparison

    telemetry_path = save_telemetry(RESULTS_DIR, payload)
    print(f"\nSaved build-only telemetry to: {telemetry_path}")
    return compile_fingerprint


def save_calibrated_runtime_profile(calibration_result, runtime, opencl_selection):
    """Persist a machine-local runtime profile from the latest calibration."""
    profile = default_runtime_profile()
    profile["training"].update(
        {
            "mode": "scheduled",
            "scheduled_training_enabled": True,
            "token_duration": calibration_result["selected_token_duration"],
            "token_duration_source": "calibrated",
            "calibrated": True,
            "training_semantics_version": TRAINING_SEMANTICS_VERSION,
            "calibration": {
                "timestamp": datetime.now().astimezone().isoformat(),
                **calibration_result,
            },
        }
    )
    profile["runtime"]["default_step_time"] = runtime.step_time
    profile["opencl"] = {
        "platform_index": opencl_selection["platform_index"],
        "device_index": opencl_selection["device_index"],
    }

    return save_runtime_profile(BASE_DIR, profile)


def run_token_duration_calibration(runtime, train_test, args, opencl_selection):
    """Calibrate the scheduled-training token duration and save the profile."""
    calibration_result = calibrate_token_duration(
        runtime,
        train_test.training_set,
        train_test.testing_set,
        candidates=args.calibration_candidates,
        baseline_duration=runtime.step_time,
        calibration_train_sequences=args.calibration_train_sequences,
        calibration_eval_examples=args.calibration_eval_examples,
        top_k=args.top_k,
    )
    runtime.configure_training(
        training_mode="scheduled",
        token_duration=calibration_result["selected_token_duration"],
        token_duration_source="calibrated",
    )
    profile_path = save_calibrated_runtime_profile(
        calibration_result,
        runtime,
        opencl_selection,
    )

    print(
        "\nReference-equivalence calibration selected token duration: "
        f"{calibration_result['selected_token_duration']:.3f} sec "
        f"(k={calibration_result['selected_k']}, dt={calibration_result['simulator_dt']:.6f})"
    )
    print(f"Saved runtime profile to: {profile_path}")
    return calibration_result, profile_path


def save_run_telemetry(context):
    """Persist the telemetry payload for a normal workflow run."""
    compiled = context.compiled
    runtime = compiled.runtime
    model_result = compiled.model_result
    opencl_selection = compiled.opencl_selection
    complexity = {
        "network": network_telemetry(model_result.model),
        "operators": operator_telemetry(runtime.sim),
    }
    invocation_estimates = {
        "training": training_invocation_estimate(
            context.train_test.training_set,
            training_mode=runtime.training_mode,
        ),
        "evaluation": evaluation_invocation_estimate(
            context.train_test.testing_set,
            max_examples=context.max_examples,
            evaluation_mode="streaming",
        ),
    }

    payload = {
        "kind": "model_run",
        "environment": {
            **environment_telemetry(),
            "opencl_platform": compiled.platform.name,
            "opencl_device": compiled.device.name,
            "opencl_platform_index": opencl_selection["platform_index"],
            "opencl_device_index": opencl_selection["device_index"],
        },
        "parameters": {
            "sub_lengths": model_result.sub_lengths,
            "sub_lengths_mode": "legacy_deferred",
            "context_length": model_defaults.CONTEXT_LENGTH,
            "rep_vocab_dim": model_defaults.VOCAB_DIMENSIONS,
            "probe_mode": model_result.probe_mode,
            "training_restriction": data_defaults.TRAINING_DOCUMENT_LIMIT,
            "testing_restriction": data_defaults.TESTING_DOCUMENT_LIMIT,
            "active_context_path": "root_context_module",
            "evaluation_mode": "streaming",
            "tokenizer": (
                runtime.tokenizer.metadata() if runtime.tokenizer is not None else None
            ),
            **runtime.training_configuration(),
        },
        "probes": {
            "mode": model_result.probe_mode,
            "created_labels": model_result.created_probe_labels,
            "skipped_labels": model_result.skipped_probe_labels,
        },
        "timings_seconds": context.timings,
        "compile_profile": compiled.compile_profile,
        "compile_fingerprint": compiled.compile_fingerprint,
        "decoder_cache": compiled.decoder_cache,
        "complexity": complexity,
        "invocation_estimates": invocation_estimates,
        "actual_simulator_invocations": {
            "training": invocation_delta(
                context.training_invocations_after,
                context.training_invocations_before,
            ),
            "evaluation": invocation_delta(
                context.evaluation_invocations_after,
                context.training_invocations_after,
            ),
            "total": context.evaluation_invocations_after,
        },
    }
    if context.evaluation_result is not None:
        payload["evaluation"] = context.evaluation_result
    if context.calibration_result is not None:
        payload["calibration"] = context.calibration_result

    telemetry_path = save_telemetry(RESULTS_DIR, payload)
    print(f"\nSaved run telemetry to: {telemetry_path}")


def maybe_save_run_telemetry(telemetry_enabled, context):
    """Honor the telemetry toggle at the application workflow boundary."""
    if not telemetry_enabled:
        print("\nTelemetry recording disabled for this run.")
        return

    save_run_telemetry(context)


def _build_options(args):
    """Keep benchmark, build-only and runtime construction on the same settings."""
    return {
        "probe_mode": args.probe_mode,
        "compile_profile_name": args.compile_profile,
        "learned_init_mode": args.learned_init_mode,
        "learned_init_seed": args.learned_init_seed,
        "architecture_name": args.architecture,
    }


def _run_compile_benchmark(args):
    """Preview or execute one benchmark without loading corpus or training state."""
    if args.dry_run:
        print("Dry run summary:")
        print(f"benchmark:               {args.benchmark}")
        print(f"architecture:            {args.architecture}")
        print(f"compile profile:         {args.compile_profile}")
        print(f"decoder cache mode:      {args.decoder_cache_mode}")
        print(f"telemetry enabled:       {not args.no_telemetry}")
        if args.benchmark == "compile-repeat-current":
            print(f"repeats:                 {args.benchmark_repeats}")
            print(f"warmup:                  {args.include_first_run_warmup}")
        return

    from utils.benchmark_compile import benchmark

    benchmark(
        BENCHMARK_MODE_MAP[args.benchmark],
        platform_index=args.opencl_platform_index,
        device_index=args.opencl_device_index,
        **_build_options(args),
        repeats=args.benchmark_repeats,
        include_first_run_warmup=args.include_first_run_warmup,
        decoder_cache_mode=args.decoder_cache_mode,
        telemetry_enabled=not args.no_telemetry,
    )


def run_application(args):
    """Dispatch both CLI entrypoints before any data, cache or device work."""
    if getattr(args, "benchmark", None):
        return _run_compile_benchmark(args)

    if getattr(args, "inspect_decoder_cache", False):
        print("\n" + format_decoder_cache_summary(inspect_decoder_cache()))
        return

    workflow_plan = resolve_workflow(args)
    timings = {}
    runtime_profile = load_requested_runtime_profile(args.use_runtime_profile)
    training_config = resolve_training_configuration(args, runtime_profile)

    if args.calibrate_token_duration:
        if training_config["training_mode"] != "scheduled":
            raise ValueError(
                "--calibrate-token-duration currently requires --train-mode scheduled"
            )
        if not workflow_plan["train"] or not args.force_retrain:
            raise ValueError(
                "--calibrate-token-duration requires an actual retraining run; "
                "use it with --train and --force-retrain"
            )

    if args.dry_run:
        print_dry_run_summary(args, workflow_plan, training_config)
        return

    checkpoint_metadata = None
    if args.inspect_checkpoint:
        try:
            checkpoint_metadata_path, checkpoint_metadata = load_checkpoint_metadata(
                args.checkpoint_path
            )
        except FileNotFoundError:
            if not args.build_only:
                raise
            print(
                f"\nCheckpoint inspection skipped: "
                f"{args.checkpoint_path} does not exist yet."
            )
        else:
            print_checkpoint_metadata(
                args.checkpoint_path,
                checkpoint_metadata_path,
                checkpoint_metadata,
            )
            if not args.build_only:
                return

    train_test = build_train_test(
        timings,
        tokenizer_name=args.tokenizer,
        tokenizer_normalization=args.tokenizer_normalization,
        tokenizer_vocab_size=args.tokenizer_vocab_size,
        tokenizer_max_subword_length=args.tokenizer_max_subword_length,
    )
    tokenizer = train_test.tokenizer
    seed_vocab_model = load_seed_vocab_model(tokenizer, train_test.training_set)
    model_vocab = build_model_vocab(seed_vocab_model, train_test.vocab, timings)

    if args.build_only:
        model_result, compile_profile_config = build_model_result(
            model_vocab,
            timings,
            **_build_options(args),
        )
        build_only_fingerprint = {
            "compile_profile": {
                "name": compile_profile_config["name"],
                "settings": compile_profile_config["settings"],
                "first_run_warmup_enabled": False,
                "profile_compile_enabled": False,
            },
            "learned_init_mode": args.learned_init_mode,
            "learned_init_seed": args.learned_init_seed,
        }
        comparison = (
            compare_architecture_to_checkpoint(
                model_result,
                model_vocab,
                training_config["step_time"],
                build_only_fingerprint,
                checkpoint_metadata,
                tokenizer=tokenizer,
            )
            if checkpoint_metadata is not None and args.compare_current_architecture
            else None
        )
        if not args.no_telemetry:
            save_build_only_telemetry(
                model_result,
                model_vocab,
                timings,
                training_config,
                compile_profile_name=compile_profile_config["name"],
                compile_profile_settings=compile_profile_config["settings"],
                learned_init_mode=args.learned_init_mode,
                learned_init_seed=args.learned_init_seed,
                tokenizer=tokenizer,
                checkpoint_comparison=comparison,
            )
        else:
            print("\nTelemetry recording disabled for this build-only run.")

        if comparison is not None:
            print_architecture_comparison(comparison)

        print("\nRun timings:\n")
        for label, elapsed in timings.items():
            print_timing(label, elapsed)
        return

    compiled = build_runtime(
        model_vocab,
        timings,
        tokenizer=tokenizer,
        opencl_platform_index=args.opencl_platform_index,
        opencl_device_index=args.opencl_device_index,
        step_time=training_config["step_time"],
        first_run_warmup=args.first_run_warmup,
        profile_compile=args.profile_compile,
        **_build_options(args),
        decoder_cache_mode=getattr(
            args,
            "decoder_cache_mode",
            cache_defaults.DEFAULT_DECODER_CACHE_MODE,
        ),
    )
    runtime = compiled.runtime
    runtime.configure_training(
        training_mode=training_config["training_mode"],
        token_duration=training_config["token_duration"],
        token_duration_source=training_config["token_duration_source"],
    )

    calibration_result = None
    if args.calibrate_token_duration:
        start = perf_counter()
        calibration_result, _profile_path = run_token_duration_calibration(
            runtime,
            train_test,
            args,
            compiled.opencl_selection,
        )
        timings["Calibration"] = perf_counter() - start

    training_invocations_before = runtime.simulator_invocation_telemetry()
    training_invocations_after = training_invocations_before

    if workflow_plan["train"]:
        start = perf_counter()
        runtime.train_or_load(
            train_test.training_set,
            checkpoint_path=args.checkpoint_path,
            force_retrain=args.force_retrain,
        )
        timings["Training"] = perf_counter() - start
        training_invocations_after = runtime.simulator_invocation_telemetry()
    elif any(
        workflow_plan[stage]
        for stage in ("eval", "demo", "interactive", "shell")
    ):
        runtime.load_checkpoint(args.checkpoint_path)

    evaluation_result = None
    evaluation_invocations_after = training_invocations_after
    if workflow_plan["eval"]:
        start = perf_counter()
        evaluation_result = evaluate_model(
            runtime,
            train_test.testing_set,
            max_examples=args.max_examples,
            top_k=args.top_k,
        )
        timings["Evaluation"] = perf_counter() - start
        evaluation_invocations_after = runtime.simulator_invocation_telemetry()

    print("\nRun timings:\n")
    for label, elapsed in timings.items():
        print_timing(label, elapsed)

    telemetry_context = RunTelemetryContext(
        compiled=compiled,
        timings=timings,
        train_test=train_test,
        max_examples=args.max_examples,
        training_invocations_before=training_invocations_before,
        training_invocations_after=training_invocations_after,
        evaluation_invocations_after=evaluation_invocations_after,
        evaluation_result=evaluation_result,
        calibration_result=calibration_result,
    )
    maybe_save_run_telemetry(not args.no_telemetry, telemetry_context)

    if workflow_plan["demo"]:
        run_demo_predictions(
            runtime,
            train_test.testing_set,
            max_examples=args.max_demo_examples,
            top_k=args.top_k,
        )

    if workflow_plan["interactive"]:
        launch_interactive_prompt(
            runtime,
            top_k=args.top_k,
            generate=args.generate,
            max_tokens=args.max_tokens,
        )

    if workflow_plan["shell"]:
        launch_runtime_shell(
            runtime,
            train_test.testing_set,
            args.checkpoint_path,
            top_k=args.top_k,
            max_tokens=args.max_tokens,
            max_examples=args.max_examples,
            max_demo_examples=args.max_demo_examples,
        )

