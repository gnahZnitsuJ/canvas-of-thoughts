"""Runtime, checkpoint, and compatibility behavior for assembled Nengo models."""

import hashlib
import os
import pickle
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from tqdm import tqdm

from config import data_defaults
from config.runtime_defaults import DEFAULT_STEP_TIME_SECONDS
from utils.forecast import forecast_pairs
from utils.processing import is_token_key, spa_key_to_token, token_to_spa_key
from utils.signal_data import SignalSpec, SignalTrace, validate_matrix, window_steps


TRAINING_SEMANTICS_VERSION = "root_context_single_pass_v1"
SIGNAL_SEMANTICS_VERSION = "timed_vectors_v1"
VALID_TRAINING_MODES = ("single_pass", "scheduled")
DEFAULT_TRAINING_MODE = "single_pass"


def build_vocabulary_fingerprint(model_vocab):
    """Hash key order and exact vectors that define learned-state coordinates."""
    digest = hashlib.sha256()
    for key, vector in zip(model_vocab.keys(), model_vocab.vectors):
        key_bytes = key.encode("utf-8")
        digest.update(len(key_bytes).to_bytes(4, "big"))
        digest.update(key_bytes)
        digest.update(np.asarray(vector, dtype="<f8").tobytes())
    return digest.hexdigest()


def resolve_checkpoint_path(filename):
    """Resolve a checkpoint file name under model/checkpoints/ and create the directory."""
    base_dir = os.path.dirname(os.path.dirname(__file__))
    checkpoint_dir = os.path.join(base_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    return os.path.join(checkpoint_dir, filename)


def read_checkpoint_document(path="checkpoint.pkl"):
    """Load a checkpoint pickle directly for no-compile inspection workflows."""
    full_path = resolve_checkpoint_path(path)

    if not os.path.isfile(full_path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    with open(full_path, "rb") as checkpoint_file:
        checkpoint = pickle.load(checkpoint_file)

    return full_path, checkpoint


def inspect_checkpoint_metadata(path="checkpoint.pkl"):
    """Return the checkpoint metadata block and resolved path without compiling."""
    full_path, checkpoint = read_checkpoint_document(path)
    return full_path, checkpoint["metadata"]


def _learning_connection_signature(conn):
    """Capture simulator-independent structure for one learned connection."""
    solver = getattr(conn, "solver", None)
    learning_rule = getattr(conn, "learning_rule_type", None)

    return {
        "pre_type": type(conn.pre_obj).__name__,
        "post_type": type(conn.post_obj).__name__,
        "pre_neurons": getattr(conn.pre_obj, "n_neurons", None),
        "post_neurons": getattr(conn.post_obj, "n_neurons", None),
        "size_in": conn.size_in,
        "size_out": conn.size_out,
        "solver": type(solver).__name__ if solver is not None else None,
        "solver_weights": getattr(solver, "weights", None) if solver is not None else None,
        "function_present": conn.function is not None,
        "learning_rule": (
            type(learning_rule).__name__ if learning_rule is not None else None
        ),
    }


def _check_training_domain(model_result, model_vocab, signal_spec):
    """Bind checkpoints and training to the coordinates used at assembly.

    Legacy result objects predate model_vocab. Assembled models carry their
    vocabulary so a caller cannot drop its fingerprint or supply another one.
    """
    if getattr(model_result, "model_vocab", model_vocab) is not model_vocab:
        raise ValueError("Use the vocabulary supplied when assembling this model")
    if signal_spec is not None and not isinstance(signal_spec, SignalSpec):
        raise TypeError("signal_spec must be a SignalSpec")
    if (model_vocab is None and signal_spec is None) or (
        model_vocab is not None and signal_spec is not None
    ):
        raise ValueError("Supply either a language vocabulary or a vector SignalSpec")


def build_architecture_signature(
    model_result,
    model_vocab,
    step_time,
    compile_fingerprint=None,
    tokenizer_metadata=None,
    *,
    signal_spec=None,
    dt=None,
):
    """Build the checkpoint-compatibility signature without requiring a simulator."""
    _check_training_domain(model_result, model_vocab, signal_spec)
    compile_fingerprint = compile_fingerprint or {}
    compile_profile = compile_fingerprint.get("compile_profile", {})

    signature = {
        "architecture_topology": model_result.architecture_topology_signature,
        "step_time": float(step_time),
        "num_learning_connections": len(model_result.learning_connections),
        "learning_connection_signatures": [
            _learning_connection_signature(conn)
            for conn in model_result.learning_connections
        ],
        "sub_lengths": model_result.sub_lengths,
        "compile_profile_name": compile_profile.get("name", model_result.compile_profile_name),
        "compile_profile_settings": dict(
            compile_profile.get("settings", model_result.compile_profile_settings)
        ),
        "learned_init_mode": compile_fingerprint.get(
            "learned_init_mode",
            model_result.learned_init_mode,
        ),
        "learned_init_seed": compile_fingerprint.get(
            "learned_init_seed",
            model_result.learned_init_seed,
        ),
    }
    if model_vocab is not None:
        signature.update(
            vocab_dim=model_vocab.dimensions,
            strict_vocab=model_result.strict,
            vocabulary_fingerprint=build_vocabulary_fingerprint(model_vocab),
            tokenizer=tokenizer_metadata,
        )
        signature["training_semantics_version"] = TRAINING_SEMANTICS_VERSION
    else:
        if dt is None:
            raise ValueError("A signal checkpoint requires simulator dt")
        signature["training_semantics_version"] = SIGNAL_SEMANTICS_VERSION
        signature["signal"] = {
            **asdict(signal_spec),
            "dt": float(dt),
            "steps_per_window": window_steps(step_time, dt),
            "seed": model_result.model.seed,
            "input_dim": model_result.input_module.dim,
            "target_dim": model_result.target_module.dim,
        }
    return signature


def _architecture_field_category(field):
    if field == "architecture_topology":
        return "structural"
    if field.startswith("compile_profile_"):
        return "compile-profile"
    if field.startswith("learned_init_"):
        return "learned-init"
    if field in {"tokenizer", "vocabulary_fingerprint"}:
        return "tokenization"
    if field in {"step_time", "training_semantics_version", "signal"}:
        return "training-semantic"
    return "structural"


def compare_architecture_signatures(saved, current):
    """Describe compatibility using the same signatures used by checkpoint loading."""
    saved = dict(saved)
    legacy_topology_assumed = False
    current_topology = current.get("architecture_topology", {})
    if (
        "architecture_topology" not in saved
        and current_topology.get("architecture_name") == "root-context-v1"
    ):
        # Checkpoints written before composable assembly can only originate
        # from the former fixed root-context builder. The assembled baseline is
        # graph-identical and preserves its explicit learned-weight order, so a
        # one-way migration is safe when every legacy field also matches.
        saved["architecture_topology"] = current_topology
        legacy_topology_assumed = True

    fields = []
    for field in sorted(set(saved) | set(current)):
        saved_value = saved.get(field)
        current_value = current.get(field)
        fields.append(
            {
                "field": field,
                "matches": saved_value == current_value,
                "saved": saved_value,
                "current": current_value,
                "category": _architecture_field_category(field),
            }
        )
    return {
        "matches": saved == current,
        "saved": saved,
        "current": current,
        "fields": fields,
        "mismatches": [field for field in fields if not field["matches"]],
        "legacy_topology_assumed": legacy_topology_assumed,
    }


def format_architecture_comparison(comparison):
    """Render a field-by-field checkpoint compatibility explanation."""
    if comparison["matches"]:
        if comparison.get("legacy_topology_assumed"):
            return (
                "Checkpoint architecture matches via the legacy "
                "root-context topology migration."
            )
        return "Checkpoint architecture matches the current signature."

    matching = [field["field"] for field in comparison["fields"] if field["matches"]]
    lines = [
        "Checkpoint architecture mismatch.",
        "",
        "Matching fields: " + (", ".join(matching) if matching else "none"),
        "",
        "Mismatched fields:",
    ]
    for mismatch in comparison["mismatches"]:
        lines.extend(
            [
                f"- {mismatch['field']} [{mismatch['category']}]",
                f"  saved:   {mismatch['saved']!r}",
                f"  current: {mismatch['current']!r}",
            ]
        )
    return "\n".join(lines)


class ModelRuntime:
    """Run training, recall, checkpoint, and calibration workflows."""

    def __init__(
        self,
        model_result,
        sim,
        model_vocab=None,
        tokenizer=None,
        step_time=DEFAULT_STEP_TIME_SECONDS,
        *,
        signal_spec: SignalSpec | None = None,
    ):
        _check_training_domain(model_result, model_vocab, signal_spec)
        if model_vocab is None and tokenizer is not None:
            raise ValueError("A tokenizer requires a vocabulary")
        self._signal_spec = signal_spec
        self.model_result = model_result
        self.model = model_result.model
        self.sim = sim
        self.model_vocab = model_vocab
        self.tokenizer = tokenizer
        self.step_time = float(step_time)
        self.compile_fingerprint = None

        if model_vocab is not None:
            # Context binding needs POS in the checkpoint vocabulary. Only token
            # rows can be scored, decoded and fed back into the next prediction.
            keys = list(model_vocab.keys())
            self.vocab_key_set = set(keys)
            rows = [i for i, key in enumerate(keys) if is_token_key(key)]
            self.prediction_tokens = [spa_key_to_token(keys[i]) for i in rows]
            vectors = model_vocab.vectors[rows]
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            self.normalized_vocab_vectors = vectors / np.maximum(norms, 1e-12)

        self.sim_run_count = 0
        self.sim_run_seconds = 0.0
        self.simulated_seconds = 0.0
        self.present_calls = 0
        self.reset_context_calls = 0

        self.training_mode = DEFAULT_TRAINING_MODE
        self.token_duration = self.step_time
        self.token_duration_source = "default"
        self.scheduled_training_enabled = False

    @property
    def signal_spec(self):
        """Keep the training domain fixed for the lifetime of these weights."""
        return self._signal_spec

    def _run_sim(self, duration):
        """Advance the simulator and account for completed calls and elapsed time."""
        start = perf_counter()
        self.sim.run(duration)
        self.sim_run_seconds += perf_counter() - start
        self.sim_run_count += 1
        self.simulated_seconds += duration

    def _set_context_reset(self, active):
        """Toggle every registered reset capability, with legacy fallback."""
        reset_handles = self.model_result.capabilities.get("resettable", [])
        if reset_handles:
            for reset_handle in reset_handles:
                reset_handle.set_reset(active)
            return

        # Compatibility for model results created before capability assembly.
        value = 1.0 if active else 0.0
        for context_module in self.model_result.active_context_modules:
            context_module.reset_value = value

    def _zero_io_buffers(self):
        """Clear buffered input/target values after scheduled training passes."""
        for module in (self.model_result.input_module, self.model_result.target_module):
            module.set(np.zeros(module.dim))

    def configure_training(
        self,
        training_mode=DEFAULT_TRAINING_MODE,
        token_duration=None,
        token_duration_source="default",
    ):
        """Set how corpus training should drive the simulator."""
        self._require_token_training()
        if training_mode not in VALID_TRAINING_MODES:
            raise ValueError(f"Unknown training mode: {training_mode}")

        if token_duration is None:
            token_duration = self.step_time
        if token_duration <= 0:
            raise ValueError("token_duration must be positive")

        self.training_mode = training_mode
        self.token_duration = float(token_duration)
        self.token_duration_source = token_duration_source
        self.scheduled_training_enabled = training_mode == "scheduled"

    def training_configuration(self):
        """Return the active training configuration for telemetry/reporting."""
        if self.signal_spec is not None:
            return {
                "training_mode": "signals",
                "training_semantics_version": SIGNAL_SEMANTICS_VERSION,
                "signal": asdict(self.signal_spec),
                "step_time": self.step_time,
                "dt": float(self.sim.dt),
            }
        return {
            "training_mode": self.training_mode,
            "training_semantics_version": TRAINING_SEMANTICS_VERSION,
            "scheduled_training_enabled": self.scheduled_training_enabled,
            "token_duration": self.token_duration,
            "token_duration_source": self.token_duration_source,
        }

    def set_compile_fingerprint(self, compile_fingerprint):
        """Attach compile-context metadata for telemetry and checkpoints."""
        self.compile_fingerprint = compile_fingerprint

    def simulator_invocation_telemetry(self):
        """Snapshot cumulative counters for computing per-stage deltas."""
        return {
            "present_calls": self.present_calls,
            "reset_context_calls": self.reset_context_calls,
            "sim_run_count": self.sim_run_count,
            "sim_run_seconds": self.sim_run_seconds,
            "simulated_seconds": self.simulated_seconds,
        }

    def _weight_signal_for_connection(self, conn):
        """Return the simulator signal that owns the live learned weights."""
        model_signals = getattr(self.sim, "model", None)
        model_signals = getattr(model_signals, "sig", None)
        if model_signals is None or conn not in model_signals:
            return None
        return model_signals[conn].get("weights")

    def _current_connection_weights(self, conn):
        """Read the live connection weights across simulator backends."""
        weight_signal = self._weight_signal_for_connection(conn)
        if weight_signal is not None and hasattr(self.sim, "signals"):
            signal_weights = self.sim.signals.get(weight_signal)
            if signal_weights is not None:
                return np.array(signal_weights, copy=True)

        return np.array(self.sim.data[conn].weights, copy=True)

    def snapshot_learning_weights(self):
        """Copy live weights in checkpoint order for persistence or calibration."""
        return [
            self._current_connection_weights(conn)
            for conn in self.model_result.learning_connections
        ]

    def restore_learning_weights(self, weights_by_connection):
        """Restore a previously captured set of learned weights."""
        for conn, weights in zip(
            self.model_result.learning_connections,
            weights_by_connection,
        ):
            self._restore_connection_weights(conn, weights)

    def clear_scheduled_inputs(self):
        """Remove any active token schedules and restore buffer-driven IO."""
        self.model_result.input_module.clear_schedule()
        self.model_result.target_module.clear_schedule()
        self._zero_io_buffers()
        self.model_result.target_module.is_recall = True

    def _vector_for(self, token):
        """Resolve a token without allowing late random vocabulary growth."""
        if self.model_vocab is None:
            raise ValueError("Token presentation requires a vocabulary")
        token_key = token_to_spa_key(token)
        if token_key not in self.vocab_key_set:
            token_key = data_defaults.UNKNOWN_TOKEN
        return self.model_vocab[token_key].v

    def format_predictions(self, predictions):
        """Render scores without changing the tokens used for feedback and scoring."""
        display = self.tokenizer.display_token if self.tokenizer is not None else str
        return ", ".join(f"{display(token)} ({score:.3f})" for token, score in predictions)

    def decode_tokens(self, tokens):
        """Render a generated sequence according to the active tokenizer."""
        if self.tokenizer is None:
            return " ".join(tokens)
        return self.tokenizer.decode(tokens)

    def _top_predictions(self, vector, top_k=3):
        """Rank encoded tokens by cosine similarity, retaining literal escapes."""
        if self.model_vocab is None:
            raise ValueError("Token ranking requires a vocabulary")
        vector_norm = np.linalg.norm(vector)
        if vector_norm == 0:
            return []

        normalized_vector = vector / max(vector_norm, 1e-12)
        similarities = self.normalized_vocab_vectors @ normalized_vector
        top_k = min(top_k, len(similarities))
        if top_k <= 0:
            return []

        top_ids = np.argpartition(similarities, -top_k)[-top_k:]
        top_ids = top_ids[np.argsort(similarities[top_ids])[::-1]]

        return [
            (self.prediction_tokens[idx], float(similarities[idx]))
            for idx in top_ids
        ]

    def current_prediction_vector(self):
        """Read the latest decoded prediction state without advancing the sim."""
        prediction_samples = self.sim.data[self.model_result.p_pred]
        if len(prediction_samples) == 0:
            probe = self.model_result.p_pred
            width = getattr(probe, "size_in", None) or self.model_result.target_module.dim
            return np.zeros(width)
        return prediction_samples[-1]

    def current_predictions(self, top_k=3):
        """Return encoded tokens and scores suitable for comparison or feedback."""
        return self._top_predictions(self.current_prediction_vector(), top_k=top_k)

    def present(self, token, target=None, learn=False):
        """Advance one buffered interval with learning gated by the target module."""
        if learn:
            self._require_token_training()
        vec = self._vector_for(token)
        self.present_calls += 1
        self.model_result.input_module.set(vec)
        if target is None:
            self.model_result.target_module.set(np.zeros(self.model_vocab.dimensions))
        else:
            self.model_result.target_module.set(self._vector_for(target))
        self.model_result.target_module.is_recall = not learn
        self._run_sim(self.step_time)

    def advance_recall(self, token, top_k=None):
        """Return the raw prediction vector or the top_k ranked encoded tokens."""
        self.present(token, learn=False)
        if top_k is None:
            return self.current_prediction_vector()
        return self.current_predictions(top_k=top_k)

    def train_pair(self, token, target):
        """Learn one pair in the current context and return to recall mode."""
        try:
            self.present(token, target=target, learn=True)
        finally:
            self.model_result.target_module.is_recall = True

    def train_sequence(self, tokens):
        """Train one sequence using single-pass next-token supervision."""
        self._require_token_training()
        self.reset_context()
        try:
            for token, target in forecast_pairs(tokens):
                self.present(token, target=target, learn=True)
        finally:
            self.model_result.target_module.is_recall = True

    def _require_token_training(self):
        if self.signal_spec is not None:
            raise ValueError("Use run_signals with explicit targets for signal training")

    def train_sequence_scheduled(self, tokens, token_duration=None):
        """Present adjacent token pairs using the common fixed-window driver."""
        self._require_token_training()
        if len(tokens) < 2:
            return
        duration = self.step_time if token_duration is None else float(token_duration)
        steps = window_steps(duration, float(self.sim.dt))
        vectors = [self._vector_for(token) for token in tokens]
        inputs, targets = zip(*forecast_pairs(vectors))
        self.reset_context()
        self._run_windows(inputs, targets, steps)

    def _run_windows(self, inputs, targets, steps):
        """Drive aligned schedules in one simulator call, without decoding.

        Nengo first samples at sim.time + dt. Half-tick boundaries keep the
        first and last samples inside their intended windows on both backends.
        """
        dt = float(self.sim.dt)
        duration = steps * dt
        start_time = float(self.sim.time) + dt / 2
        source = self.model_result.input_module
        teacher = self.model_result.target_module
        try:
            source.set_schedule(inputs, start_time=start_time, token_duration=duration)
            if targets is not None:
                teacher.set_schedule(targets, start_time=start_time, token_duration=duration)
            teacher.is_recall = targets is None
            self._run_sim(len(inputs) * duration)
        finally:
            self.clear_scheduled_inputs()

    def run_signals(
        self, inputs, *, targets=None, reset_context=True, probe="prediction"
    ) -> SignalTrace:
        """Present one row per step_time and capture a named full-rate probe.

        Inputs and optional targets are finite matrices with a shared number
        of windows. Omitting targets requests recall. Explicit targets,
        including zeros, require a vector model configured with a SignalSpec.
        The graph owns learning dynamics, including pending updates. No
        decoded output is fed back.
        """
        dt = float(self.sim.dt)
        steps = window_steps(self.step_time, dt)
        inputs = validate_matrix(inputs, name="inputs")
        if inputs.shape[1] != self.model_result.input_module.dim:
            raise ValueError("Input width must match the input module")
        if targets is not None:
            if self.signal_spec is None:
                raise ValueError("Supervised signals require a SignalSpec")
            targets = validate_matrix(targets, name="targets")
            if targets.shape != (len(inputs), self.model_result.target_module.dim):
                raise ValueError("Targets must match input length and target module width")

        if not isinstance(probe, str):
            raise ValueError("Select a probe by name")
        selected = self.model_result.probes.get(probe)
        if selected is None:
            raise ValueError(f"Unknown probe: {probe!r}")
        if selected.sample_every not in (None, dt):
            raise ValueError("Signal traces require one probe sample per simulator tick")

        # Clear a prior buffered token before any reset pulse. A reset
        # affects model memory, not the clock or the simulator's probe history.
        self.clear_scheduled_inputs()
        if reset_context:
            self.reset_context()
        start_tick = int(self.sim.n_steps)
        offset = len(self.sim.data[selected])
        self._run_windows(inputs, targets, steps)
        values = np.array(self.sim.data[selected][offset:], copy=True)
        count = len(inputs) * steps
        if len(values) != count:
            raise RuntimeError(f"Expected {count} new probe samples, found {len(values)}")
        return SignalTrace(
            times=(start_tick + np.arange(1, count + 1)) * dt,
            values=values,
            dt=dt,
            steps_per_window=steps,
            probe=probe,
            synapse=str(selected.synapse) if selected.synapse is not None else None,
        )

    def train_corpus(self, sequences):
        """Train the corpus using single-pass stepwise presentations."""
        self._require_token_training()
        for tokens in tqdm(sequences, desc="Training single-pass"):
            if len(tokens) > 1:
                self.train_sequence(tokens)

    def train_corpus_scheduled(self, sequences, token_duration=None):
        """Train the corpus using one scheduled run per sequence."""
        self._require_token_training()
        duration = self.token_duration if token_duration is None else token_duration
        for tokens in tqdm(sequences, desc="Training scheduled"):
            if len(tokens) > 1:
                self.train_sequence_scheduled(tokens, token_duration=duration)

    def predict_next(self, token, top_k=3):
        """Advance the existing context by one token and rank its successors."""
        return self.advance_recall(token, top_k=top_k)

    def predict_next_sequence(self, tokens, top_k=3, reset_context=True):
        """Consume the sequence in recall mode, optionally continuing prior state."""
        if self.model_vocab is None:
            raise ValueError("Token prediction requires a vocabulary")
        if reset_context:
            self.reset_context()

        for token in tokens:
            self.present(token, learn=False)

        return self.current_predictions(top_k=top_k)

    def interactive_predict(self, text, top_k=5, reset_context=True):
        """Tokenize a prompt and leave context unchanged for empty input."""
        tokens = (
            self.tokenizer.encode(text)
            if self.tokenizer is not None
            else text.strip().split()
        )

        if len(tokens) == 0:
            return []

        return self.predict_next_sequence(
            tokens,
            top_k=top_k,
            reset_context=reset_context,
        )

    def generate(
        self,
        prompt,
        max_tokens=20,
        top_k=5,
        reset_context=True,
        verbose=False,
    ):
        """Return encoded prompt and generated tokens, advancing context in place.

        Literal escapes must survive feedback. Decode the complete sequence
        for display so a multibyte character can span several predictions.
        """
        if self.model_vocab is None:
            raise ValueError("Token generation requires a vocabulary")
        tokens = (
            self.tokenizer.encode(prompt)
            if self.tokenizer is not None
            else prompt.strip().split()
        )

        if len(tokens) == 0:
            return []

        if reset_context:
            self.reset_context()

        generated = list(tokens)

        # Build initial context once, then keep advancing from current state.
        for token in tokens:
            self.present(token, learn=False)

        for _ in range(max_tokens):
            top_predictions = self.current_predictions(top_k=top_k)

            if len(top_predictions) == 0:
                break

            next_token = top_predictions[0][0]
            generated.append(next_token)

            if verbose:
                print(f"next -> {self.format_predictions(top_predictions)}")

            # Feed prediction back into the same stateful context path.
            self.present(next_token, learn=False)

        return generated

    def runtime_status_snapshot(self):
        """Collect stable runtime state for the developer shell and telemetry views."""
        return {
            "step_time": self.step_time,
            "training": self.training_configuration(),
            "invocations": self.simulator_invocation_telemetry(),
            "compile_fingerprint": self.compile_fingerprint,
        }

    def reset_context(self):
        """Pulse all reset handles for one presentation interval."""
        self.reset_context_calls += 1
        self._set_context_reset(True)
        try:
            self._run_sim(self.step_time)
        finally:
            self._set_context_reset(False)

    def _architecture_signature(self):
        """Use the same compatibility fields as build-only checkpoint inspection."""
        return build_architecture_signature(
            self.model_result,
            self.model_vocab,
            self.step_time,
            compile_fingerprint=self.compile_fingerprint,
            tokenizer_metadata=(
                self.tokenizer.metadata() if self.tokenizer is not None else None
            ),
            signal_spec=self.signal_spec,
            dt=self.sim.dt if self.signal_spec is not None else None,
        )

    def save_checkpoint(self, path="checkpoint.pkl"):
        """Atomically replace a checkpoint after writing all ordered weights."""
        checkpoint = {
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "architecture": self._architecture_signature(),
                "compile_fingerprint": self.compile_fingerprint,
            },
            "weights": self.snapshot_learning_weights(),
        }
        full_path = resolve_checkpoint_path(path)

        # A sibling stays on the same filesystem. Close it before replacement
        # on Windows so a write or rename failure leaves the old file intact.
        temporary = NamedTemporaryFile(dir=os.path.dirname(full_path), delete=False)
        try:
            with temporary:
                pickle.dump(checkpoint, temporary)
            os.replace(temporary.name, full_path)
        finally:
            Path(temporary.name).unlink(missing_ok=True)

        print(f"\nSaved checkpoint to: {full_path}")

    def _restore_connection_weights(self, conn, weights):
        """Write learned weights back to the live simulator state."""
        current_weights = self._current_connection_weights(conn)

        if current_weights.shape != weights.shape:
            raise ValueError(
                "Checkpoint weight shape mismatch for "
                f"{conn}: expected {current_weights.shape}, "
                f"found {weights.shape}"
            )

        weight_signal = self._weight_signal_for_connection(conn)
        if weight_signal is not None and hasattr(self.sim, "signals"):
            signal_weights = self.sim.signals.get(weight_signal)
            if signal_weights is not None:
                try:
                    signal_weights[...] = weights
                except (TypeError, ValueError):
                    self.sim.signals[weight_signal] = np.array(weights, copy=True)

        # Keep the backend-independent data view in sync when it is writable.
        try:
            self.sim.data[conn].weights[...] = weights
        except (TypeError, ValueError):
            pass

    def load_checkpoint(self, path="checkpoint.pkl"):
        """Check compatibility and restore weights in architecture checkpoint order."""
        full_path, checkpoint = read_checkpoint_document(path)
        metadata = checkpoint["metadata"]
        saved_weights = checkpoint["weights"]

        saved_arch = metadata["architecture"]
        current_arch = self._architecture_signature()

        comparison = compare_architecture_signatures(saved_arch, current_arch)
        if not comparison["matches"]:
            raise ValueError("\n" + format_architecture_comparison(comparison))

        expected = len(self.model_result.learning_connections)
        actual = len(saved_weights)

        if expected != actual:
            raise ValueError(
                "Checkpoint mismatch: "
                f"expected {expected} learning connections, "
                f"found {actual}"
            )

        self.restore_learning_weights(saved_weights)

        print(f"\nLoaded checkpoint from: {full_path}")
        print(f"Checkpoint timestamp: {metadata['timestamp']}")

    def train_or_load(
        self,
        sequences,
        checkpoint_path="checkpoint.pkl",
        force_retrain=False,
    ):
        """Reuse an existing checkpoint unless forced to train and replace it.

        An incompatible checkpoint raises an error so a routine load cannot
        silently overwrite learned weights.
        """
        self._require_token_training()
        full_path = resolve_checkpoint_path(checkpoint_path)

        if not force_retrain and os.path.isfile(full_path):
            print("\nCheckpoint found. Loading...")
            self.load_checkpoint(checkpoint_path)
            return

        if self.training_mode == "scheduled":
            print("\nTraining model with scheduled corpus input...")
            self.train_corpus_scheduled(sequences, token_duration=self.token_duration)
        else:
            print("\nTraining model with single-pass stepwise input...")
            self.train_corpus(sequences)

        self.save_checkpoint(checkpoint_path)
