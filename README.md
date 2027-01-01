This project is an attempt to create a NLP model using Nengo, specifically NengoSPA. Learn more about it at https://www.nengo.ai/.

Originally, it started as my final project for AMATH 445 (Scientific Machine Learning) at the University of Waterloo. See https://github.com/gnahZnitsuJ/F24-AMATH-445.

## Requirements

The recorded working environment uses Python 3.10.11 on Windows. Python package
versions are pinned in `requirements.txt` because the Nengo, NumPy, and SciPy
versions participate in decoder-cache and checkpoint compatibility.

The full runtime also requires:

- a working OpenCL implementation supplied by your GPU or CPU driver
- the NLTK Reuters corpus, which is data and is therefore not installed by pip

From PowerShell, create an isolated environment and install everything with:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m nltk.downloader reuters
```

Verify the complete environment before starting an expensive build:

```powershell
.\.venv\Scripts\python.exe -m launcher doctor
.\.venv\Scripts\python.exe -m launcher run --dry-run
```

### Startup and prerequisite checks

`launcher` is the repository-level application entry point. It uses only the
Python standard library until prerequisites have been checked, so `doctor` can
still start and give repair instructions when packages such as Nengo are
missing.

| Command | Purpose |
| --- | --- |
| `python -m launcher doctor` | Run the comprehensive diagnostic: exact direct-package versions and imports, `pip check`, Reuters availability, and OpenCL discovery. |
| `python -m launcher run ...` | Perform a fast missing-package gate, then lazily import and run the model. Corpus and OpenCL errors are reported when those resources are used. |
| `python model/main.py ...` | Preserve the historical command surface while delegating startup to `launcher`. |
| `python model/main.py --check-environment` | Legacy alias for `python -m launcher doctor`; use it by itself. |

The lightweight gate intentionally runs on every model launch. The comprehensive
diagnostic does not: run `doctor` after setup, dependency or driver changes, or
when troubleshooting. A separate `python -m pip check` is normally redundant
because `doctor` already includes it.

The remaining examples use `python` for readability. Either activate the
environment with `.\.venv\Scripts\Activate.ps1` first or replace `python` with
`.\.venv\Scripts\python.exe`.

## Running

The default behavior now uses a cheaper development loop:

```bash
python -m launcher run
```

`python model/main.py ...` remains supported as a compatibility entrypoint, but
the top-level launcher is canonical because it owns application-wide startup
and prerequisite handling outside the model import graph.

That default path trains or loads the model, records telemetry, and stops before
evaluation, demo prediction dumps, or interactive mode.

If you want the leanest normal run and do not need a results file, add
`--no-telemetry` to skip telemetry recording entirely.

Use `--full` when you want the original end-to-end behavior:

```bash
python -m launcher run --full
```

This runs the whole user-facing workflow in one go:
- train or load a checkpoint
- run evaluation
- print sample next-token predictions
- launch interactive mode

You can now run individual stages during development:

```bash
python -m launcher run --train --no-eval --no-demo --no-interactive
python -m launcher run --eval --max-examples 50
python -m launcher run --demo --max-demo-examples 10 --top-k 3
python -m launcher run --interactive --generate --top-k 5 --max-tokens 15
python -m launcher run --shell --top-k 5 --max-tokens 15
python -m launcher run --train --probe-mode minimal
python -m launcher run --train --no-eval --opencl-platform-index 0 --opencl-device-index 0
python -m launcher run --dry-run --compile-profile fast-solver
python -m launcher run --build-only --probe-mode minimal --compile-profile fast-solver
python -m launcher run --inspect-checkpoint --checkpoint-path reuters_checkpoint.pkl
python -m launcher run --build-only --inspect-checkpoint --compare-current-architecture
python -m launcher run --dry-run --tokenizer bpe-v1
python -m launcher run --inspect-decoder-cache
```

- `python -m launcher run --train --no-eval --no-demo --no-interactive`
  trains or loads the model, writes telemetry, and exits. This is the most useful
  quick smoke-test path when you want to verify that the model still builds and
  checkpoint loading still works.
- `python -m launcher run --eval --max-examples 50`
  loads the checkpoint, evaluates up to `50` next-token prediction examples, prints
  the evaluation result, records telemetry, and exits.
- `python -m launcher run --demo --max-demo-examples 10 --top-k 3`
  loads the checkpoint and prints up to `10` human-readable sample predictions with
  the top `3` candidates for each prefix. This is useful for a quick qualitative
  check of model behavior.
- `python -m launcher run --interactive --generate --top-k 5 --max-tokens 15`
  loads the checkpoint and opens the realtime prompt. With `--generate`, the model
  continues autoregressively after your prompt, showing up to `5` candidates per
  step and stopping after `15` generated tokens unless you end earlier.
- `python -m launcher run --shell --top-k 5 --max-tokens 15`
  loads the checkpoint and opens a persistent developer shell on top of the
  already-compiled runtime. That shell can run status, reset, predict, generate,
  eval, demo, and checkpoint reload commands without paying compile cost again.
- `python -m launcher run --train --probe-mode minimal`
  builds the normal workflow with only the required prediction probe. This is
  the lighter instrumentation mode for compile-sensitive development runs.
- `python -m launcher run --train --no-eval --opencl-platform-index 0 --opencl-device-index 0`
  runs the normal workflow but pins execution to a specific OpenCL platform and
  device index, which is useful on machines with multiple OpenCL providers.
- `python -m launcher run --dry-run --compile-profile fast-solver`
  resolves the workflow, runtime settings, checkpoint target, and compile knobs
  without loading data or building the Nengo model.
- `python -m launcher run --build-only --probe-mode minimal --compile-profile fast-solver`
  loads data, builds the Python Nengo model, reports build timing and network
  complexity, and stops before simulator compilation.
- `python -m launcher run --inspect-checkpoint --checkpoint-path reuters_checkpoint.pkl`
  prints saved checkpoint metadata, including compile-profile and learned-init
  information, without building or compiling the model.
- `python -m launcher run --build-only --inspect-checkpoint --compare-current-architecture`
  combines checkpoint inspection with a current build-only pass so you can
  compare the saved architecture signature against the present build before
  paying OpenCL compile cost.
- `python -m launcher run --dry-run --tokenizer bpe-v1`
  selects a versioned tokenizer profile. Available profiles are `word-v1`,
  `bpe-v1`, `unigram-v1`, `character-v1`, and `byte-v1`. Tokenizer changes use
  independent seed-vector caches and are checkpoint-incompatible by design.
- `python -m launcher run --inspect-decoder-cache`
  reports the persistent Nengo decoder-cache path, dependency namespace, size,
  and file count without loading data or constructing a simulator.

### Checkpoint compatibility and scheduled training

The position vector (`POS`) now uses the model seed. Identical token vectors,
tokenizer settings and architecture can be rebuilt across processes without
depending on unrelated random draws. Checkpoints saved with an earlier random
position vector can fail the vocabulary fingerprint check. Keep the old file
and train to a new `--checkpoint-path` if the comparison reports a mismatch.

With `--train-mode scheduled`, input and target advance together from the
first simulator sample. Set `--token-duration` in seconds to a whole number
of simulator steps, at least one. Recalibrate previously tuned durations
before comparing scheduled training runs.

### Persistent decoder solves

Scientific `random-function` builds now use the committed learned-initialization
seed (`42`) and Nengo's exact disk decoder cache. The first compatible build
performs the normal full solves; later processes and machine restarts reuse the
stored decoder arrays instead of solving them again. Nengo's numerical cache key
remains authoritative, so changes to solver inputs, evaluation points, targets,
or RNG state produce a cache miss and a fresh solve. Canvas also verifies the
stored decoder shape, dtype, and SHA-256 digest before accepting a reuse hit.

Canvas keeps these generated artifacts outside the OneDrive checkout in a
project-specific, dependency-versioned machine-local directory. The default
cache budget is 4 GiB. Set `CANVAS_DECODER_CACHE_DIR` to relocate the root.
This decoder state is independent of PES training checkpoints: the cache holds
the initialized NEF solves, while checkpoints hold learned runtime weights.

Use `--decoder-cache-mode refresh` to clear and rebuild the active Canvas
dependency namespace, or `--decoder-cache-mode off` for a controlled run that
neither reads nor writes decoder artifacts. Normal and benchmark telemetry
records solver reuse/solve counts and per-learned-connection outcomes. Because
the deterministic default establishes a new canonical initialization, older
checkpoints whose learned-init seed was recorded as `None` are intentionally
checkpoint-incompatible.

Compare how profiles segment representative text without building Nengo:

```bash
python scripts/compare_tokenizers.py --text "Café can't cost 12.50€ 👩🏽‍💻."
python scripts/compare_tokenizers.py --reuters-docs 2
```

The comparison reports token counts, unique-token counts, normalized round-trip
behavior, fingerprints, and a token preview. Repeat `--tokenizer PROFILE` to
limit the comparison or add `--json` for machine-readable output.

Compile benchmark modes are available through the application launcher:

```bash
python -m launcher run --benchmark compile-current
python -m launcher run --benchmark compile-components
python -m launcher run --benchmark compile-full
python -m launcher run --benchmark compile-repeat-current --benchmark-repeats 2
```

- `compile-current`
  benchmarks the current model configuration and records compile/build telemetry for
  the main architecture as it is currently set up.
- `compile-components`
  runs component-level benchmark cases so you can compare the relative cost of
  pieces like `ContextModule`, `BaseComponent`, and related structures.
- `compile-full`
  runs the broader benchmark suite, including scaling-oriented cases, for deeper
  compile-time investigation.
- `compile-repeat-current`
  recompiles the current architecture repeatedly in one process so you can
  compare cold-versus-warm compile behavior and optional post-compile warmup cost.

Add `--dry-run` to preview a benchmark without selecting a device, refreshing
the decoder cache or compiling. Benchmark modes reject `--build-only`,
`--inspect-checkpoint` and `--inspect-decoder-cache`. Use `--no-telemetry`
to keep console timings and skip both results files. Cache policy remains
independent of telemetry.

By default, benchmarks write timestamped telemetry JSON and a Markdown
summary to `model/results/`. The console and telemetry identify the OpenCL
platform and device. Telemetry also records the probe mode and which probes
were created or skipped.

## Timed signals and forecasts

Run a small CPU example after installing the Python requirements. It uses
the same assembly and simulation tools as the language workflow. It runs
without Reuters, OpenCL, or a saved checkpoint.

```bash
python scripts/run_signal_example.py --horizon 3
```

The [example](scripts/run_signal_example.py) teaches a readout to forecast
a two-dimensional periodic signal three observations ahead. It then withholds
targets for another period of the same waveform. The two reported mean squared
errors measure the entire predicted path and its final observation. A path can
end in the right place and still take the wrong route.

### Supply your own data

With `model/` on the Python import path, prepare observations separately from
the simulator. Split sequences **before** forming pairs to keep labels on
their own side of the split. Each row is one observation.

```python
from components.runtime import ModelRuntime, SignalSpec
from utils.forecast import forecast_pairs, score_path

# result and sim come from your vector graph and its Nengo simulator.
task = SignalSpec(representation="xy-v1", objective="forecast-3")
runtime = ModelRuntime(result, sim, signal_spec=task, step_time=0.02)
inputs, targets = zip(*forecast_pairs(train_rows, horizon=3))
runtime.run_signals(inputs, targets=targets)

observations, expected = zip(*forecast_pairs(test_rows, horizon=3))
trace = runtime.run_signals(observations)
scores = score_path(trace.window_ends, expected)
```

- `forecast_pairs` also works on tokens. A positive horizon counts rows.
  A sequence no longer than the horizon yields no pairs. Check for enough
  observations before unpacking.
- `run_signals` accepts finite real matrices. Inputs and targets share a row
  count and can have different widths. An explicit zero target requests
  learning. Omitting targets requests recall. This method never feeds back
  a decoded word. A graph may have its own recurrent connections.
- Each row lasts `step_time` seconds, a positive whole number of simulator
  ticks. Set it to `sim.dt` to supply a new vector every tick. By default
  the runtime pulses the graph's reset handles first. Pass
  `reset_context=False` to continue from the current state. Reset advances
  the clock by one window. It only resets state managed by those handles.
- Select a full-rate probe by name with `probe=`. The default `prediction`
  probe has a 10 ms low-pass filter. `trace.times` and `trace.values` cover
  only the new samples after reset. Times are absolute seconds.
  `trace.window_ends` selects the last sample in each window.
  `score_path` compares two equally shaped matrices offline.
- Existing language runtimes can observe vectors with `run_signals(inputs)`.
  Their training methods keep next-token supervision. Use a vector graph
  and a `SignalSpec` for explicit signal targets.

### Assemble a vector graph

Use `components.net_comp.build_vector_model(spec, registry, dimensions=...)`
with an `ArchitectureSpec` and a component registry. Keep the `input`, `target`,
`primary_memory` and `prediction` roles. The built-in input and target
sources accept independent `dimensions`. Connect `vector` ports directly
or convert between signal types inside a component with explicit ports.

The graph owns the learning rule. Gate its error with the target handle's
`is_recall` flag as in the example. A simulator can still apply an update
queued on the last training tick. Check for this when comparing weights
across the training boundary. Use separate checkpoint paths and update the
`SignalSpec` names when coordinates, objectives or feedback change. These
names are compatibility metadata. They do not implement those behaviors.

### Prepare language and audio tasks

Run the [CPU task runner](scripts/run_stream_tasks.py) on the built-in text,
a small local Reuters sample, two UTF-8 files, or two mono PCM16 WAV files.
No command downloads a corpus. The optional `--nengo` check also runs the
two-channel CPU graph on bytes, filtered bytes or blocks.

```bash
python scripts/run_stream_tasks.py
python scripts/run_stream_tasks.py --reuters --representation blocks --nengo
python scripts/run_stream_tasks.py --train train.txt --test test.txt --representation teacher --context 8 --horizon 4 --stride 2 --save windows.npz
python scripts/run_stream_tasks.py --train train.wav --test test.wav --representation wav --size 160
```

Every example has a visible context and a hidden continuation. A cut is the
index of the first hidden row within its document. Context, horizon and stride
default to 2, 3 and 1 rows. The runner requires at least two observed rows for
recall. It discards incomplete windows. Text has no inherent playback speed.

| `--representation` | Observations and targets |
| --- | --- |
| `bytes` | Map each normalized UTF-8 byte to a point on the unit circle. |
| `filtered` | Retain 90% of the previous filtered vector. Predict raw byte vectors to avoid copying filter history into the target. |
| `blocks` | Reset the filter every 16 bytes and keep the last vector of each complete block. Change the block length with `--size`. |
| `words`, `characters` | Fit small Word2Vec embeddings on training text only. Unseen units map to zero. Optional `--size` averages disjoint groups. |
| `learned` | Fit a linear projection of current bytes onto a direction predictive of future observations. Freeze it before evaluation. |
| `teacher` | Observe bytes and predict later activity of a separate fixed recurrent network that experienced the continuation. |
| `wav` | Read equal-rate mono PCM16 files in frames of `--size` samples, default 160. The sample rate determines the frame duration. |

The runner fits small in-memory baselines. Use short files. The label reader
uses a dense target matrix with one column per training label. For unpooled
text it reports both current-label recovery and next-label prediction on
causal activity. These readers see each document in order. The numerical
forecasts start from fresh state per context. Scores in different coordinate
systems or at different sampling rates are not directly comparable.

`--save` creates a new compressed NumPy archive without overwriting a file.
Load it with `np.load(path, allow_pickle=False)`. The `train_` and `test_`
prefixes each have `inputs` shaped (examples, context, input width), `future`
shaped (examples, horizon, target width), `document`, `cut` and, for unpooled
text, `future_labels`. The archive stores prepared examples and settings.
It does not contain a fitted encoder or model checkpoint. Treat exported
labels and vectors as corpus data.

### Use the same cut for different objectives

With `model/` on the Python import path, supply your own train and test text
or use `partition_documents(partition, encode)` with a fitted corpus partition.

```python
from streams.dynamics import Reservoir
from streams.encoding import byte_vectors
from streams.learning import Forecast
from streams.tasks import text_documents, windows, training_rows
from utils.forecast import score_path
from utils.tokenization import build_tokenizer

docs = list(text_documents(
    {"a": "Mira passes the key."}, {"b": "Sam returns the key."},
    tokenizer=build_tokenizer("byte-v1"), encode=byte_vectors,
))
examples = list(windows(docs, context=4, horizon=3))
train = [w for w in examples if w.split == "train"]
trial = next(w for w in examples if w.split == "test")
memory = Reservoir(input_width=2, seed=0)
reader = Forecast.fit(train, objective="path", observe=memory.observe)
scores = score_path(reader.predict(trial.inputs), trial.future)
x, y = training_rows(train, objective="path")  # 8 input and 6 target columns
```

- [Tasks](model/streams/tasks.py) keep observations, teacher rows and text
  labels aligned. Choose `next`, `endpoint`, `path` or `recall`. Recall targets
  an earlier observation. Use the last state of an observer to prevent the
  reader from directly copying that row. Without an observer, `Forecast` sees
  the entire flattened context. `training_rows` packs the ordered target into
  one row per cut for `run_signals(x, targets=y)` on a matching vector graph.
  Reset state between independent trials as needed.
- [Learning](model/streams/learning.py) provides regularized linear readouts,
  label decoding and a reduced-rank predictive encoder. Supply a separate
  teacher with `teacher_document` or use `lookup_vectors` with your own
  embedding table. Keep fitted preprocessing on the training side.
- [Dynamics](model/streams/dynamics.py) fits one readout across silent steps
  of a fixed recurrent reservoir. Compare evolving states with the last cue
  state repeated or the same trajectory shuffled. For a Nengo runtime use
  `silent_rollout(runtime, inputs, steps)` to record a zero-drive interval
  without targets or decoded feedback. Residual filters can still produce
  activity. The optional Nengo check trains adjacent vectors separately.
- [Alternative futures](model/streams/alternatives.py) counts and samples
  whole paths for exact training cues. An unseen cue raises `KeyError`.
  The [key story](model/streams/world.py) supplies text and known holder
  states. The runner hides direction for the frequency example and retains
  it for a separate held-out forecast. The labels come from the generator.

## Combining language representations

The [fusion runner](scripts/run_fusion.py) compares four ways to predict one answer
label from several views of a prompt. Each branch has its own state, width and
update schedule. It runs without a corpus download, saved model or GPU.

```bash
python scripts/run_fusion.py --details
python scripts/run_fusion.py --diagnostic --details
python scripts/run_fusion.py --word-memory presence --rounds 1
python scripts/run_fusion.py --data prompts.jsonl --guide word --prompt "Who holds the key?"
```

The default uses eight prompts for training and four with a different wording
for evaluation. The two possible holders are Mira and Leo. Passing means
giving the key to the other person. The diagnostic instead supplies holder and
action as separate numbers and replays all four training combinations. Use
the diagnostic to check interaction logic, never as a generalization score.

For your own short prompts, supply one JSON object per UTF-8 line. Use unique
IDs and separate train and test rows. The answer can be any nonempty string.
The reader chooses one training label per prompt. No text generator is fitted.

```jsonl
{"id":"a","split":"train","prompt":"Mira kept the key.","answer":"Mira"}
{"id":"b","split":"train","prompt":"Leo kept the key.","answer":"Leo"}
{"id":"c","split":"test","prompt":"The key stayed with Mira.","answer":"Mira"}
```

### Branches and decisions

[Text branches](model/fusion/text.py) use fixed, deterministic feature vectors
and independent recurrent reservoirs for characters, words and three-token
groups. Group inputs average word vectors. They have no assumed semantic
meaning. Pass `--phrase-order` to shift word coordinates by position before
pooling. This can retain distinctions such as *Mira gave Leo* versus *Leo
gave Mira*. Replace a branch with `TextBranch(kind, encode, observe, ...)` to
supply your own causal encoder and observer. Both receive ordered sequences,
must start fresh per prompt and must never use a later row to change an
earlier one. Use `--word-memory presence` to replace the word reservoir with
a training-vocabulary indicator that discards order and retains seen tokens.

[Alignment](model/fusion/alignment.py) uses offsets in NFC-normalized text.
A character waits for boundary confirmation, words and complete groups wait
for whitespace, and end of input releases the remaining complete spans.
Only the latest released state is visible at a cut. For a partial prefix,
pass the full text and explicit `cuts` to `text_views`. Passing a truncated
string declares an earlier end of input. Custom views should use `align`
with the same cuts. Manually constructed views without clock metadata rely
on the caller to synchronize them.

| Reader | Behavior |
| --- | --- |
| Parallel | Mix scores over a common answer vocabulary, with equal or specified nonnegative weights. |
| Adaptive | Learn a softmax gate on the aligned states and availability flags. Its weights apply only to available branches. |
| Guided | Start from the guide's provisional answer and fit a correction using interactions with the other branches. Recompute it from current observations at each update. |
| Recurrent | Carry the revised guide across updates. Project it back to each branch, collect bounded proposals and update synchronously for `--rounds` rounds per event. |

The guide defaults to the word branch. Until it appears, guided models
average the available predictions. A lone guide supplies its answer without
a correction. With no new observation the guide holds its state. Each call
starts a fresh episode. Only readers and the adaptive gate are fitted.
Feedback projections and reservoir dynamics stay fixed. The runner also
reports single-branch and joint linear controls and a quadratic kernel
reader on the word state alone. Use small datasets. The quadratic control
requires a matrix with one row and column per training episode.

With `model/` on the Python import path, [Fusion](model/fusion/model.py)
accepts `Episode(key, split, views, answer)` training examples. Each
`views` mapping comes from `text_views(prompt, branches)`.

```python
from fusion.model import Fusion
from fusion.text import text_views

reader = Fusion.fit(train, mode="recurrent", guide="word", rounds=3)
views = text_views(prompt, branches)
answer = reader.predict(views)
trace = reader.trace(views)
```

`trace.scores` uses `reader.vocabulary` order. `trace.branch_scores` and
`trace.weights` use `reader.names` order. Weights describe the provisional
mixture only. Inspect `trace.correction` for the residual and `trace.state`
for the shared memory in guided and recurrent modes.

### Optional GPU feedback

```bash
python scripts/run_fusion.py --feedback-device gpu --details
python scripts/benchmark_fusion.py --batches 1 4 32 --repeats 7
```

CPU is the default. The GPU option runs the guided and recurrent memory
updates during fitting and inference on a float64 OpenCL GPU. Text processing,
reservoirs, direct cross terms, fitting the readouts, scoring and the other
two modes stay on CPU. It uses the existing PyOpenCL dependency. Run
`python -m launcher doctor` to list devices. Set `CANVAS_OPENCL_PLATFORM_INDEX`
and `CANVAS_OPENCL_DEVICE_INDEX` to select a GPU other than device 0 on
platform 0. Incompatible devices and excessive widths raise errors.

For repeated calls, import `OpenCLFeedback` from `fusion.opencl` and reuse one
instance as `feedback_backend` in `Fusion.fit` with guided or recurrent mode.
Use `reader.trace_many(views_list)` or `reader.predict_many(views_list)` for
independent prompts of different lengths. Each prompt occupies one work-group.
Its widest branch must fit in `backend.max_width`. Keep episodes short and
batch sizes within device memory. Each call transfers inputs and returns
state histories before the CPU computes scores.

The benchmark checks CPU and GPU states, scores and decisions before timing.
It reports device setup separately and alternates the order of warm predictions.
It cycles through four precomputed test prompts. Times include transfers and
CPU scoring, exclude text encoding and fitting, and depend on the device.
Set `CANVAS_TEST_GPU=1` to include the hardware check in unittest discovery.

## Named Development Workflows

The transparent PowerShell wrapper keeps the baseline and development
configurations explicit and prints the complete resolved command before running it:

```powershell
./scripts/model_workflows.ps1 plan
./scripts/model_workflows.ps1 build-check
./scripts/model_workflows.ps1 checkpoint-check
./scripts/model_workflows.ps1 architecture-check
./scripts/model_workflows.ps1 compile-baseline
./scripts/model_workflows.ps1 compile-dev
./scripts/model_workflows.ps1 shell-dev
```

The scientific baseline is `debug + full + random-function`. The non-baseline
development configuration is `minimal + fast-solver + zero-nosolver`; it has
different checkpoint compatibility and initial learning conditions. Use
`-ShowOnly` to inspect a workflow without executing it and pass additional model
arguments after the wrapper options when needed.

## Testing

Run the hermetic automated suite from the repository root:

```bash
python -m unittest discover -s tests -v
```

For a quick regression check of only the launcher, missing-dependency messages,
version validation, Reuters check, and OpenCL diagnostic behavior, run:

```bash
python -m unittest discover -s tests -p "test_environment_check.py" -v
```

This focused test uses mocks for external resources; it validates the checking
workflow without requiring a GPU or downloading Reuters. Use `launcher doctor`
to validate the active machine, and run the full suite before merging broader
changes.

The suite combines independently derived behavioral contracts with focused
regression tests. The accepted-contract modules use hand-calculated examples,
state-recording fakes, boundary values, exact JSON round trips, and public CLI
outcomes rather than reproducing implementation tables or call transcripts.

For a quick check that important pure-contract tests can actually detect
plausible faults, run the deterministic mutation sentinels:

```bash
python scripts/verify_test_sentinels.py
```

The script copies only the required source and tests into a temporary directory,
applies a set of exact mutations, and requires the owning tests to fail. It never
mutates the working tree. These sentinels cover selected contracts in signal
handling, architecture, workflow and telemetry. They complement build, simulator,
OpenCL, checkpoint and model-quality checks.

## Comparing Telemetry

Compare any two or more compile, run, or build-only telemetry files without
loading Nengo:

```bash
python scripts/compare_telemetry.py model/results/before.json model/results/after.json --vary compile_profile --markdown comparison.md --csv comparison.csv
```

The first selected record is the delta reference. The tool prints a concise
console table, checks backend/device/dimension/context/profile/init controls,
warns about unintended differences, and includes absolute and percentage deltas.
Use `--strict` to fail on unexpected control changes, `--since`/`--until` for ISO
timestamp filtering, or repeat `--where FIELD=VALUE` to filter normalized
fingerprint fields. Run `python scripts/compare_telemetry.py --help` for the field
and output options.

Useful flags:

- `--full`
  run the full workflow instead of the cheaper default path
- `--dry-run`
  print the resolved workflow and runtime plan without building the Nengo model
- `--build-only`
  build the Python Nengo model and stop before simulator compilation
- `--inspect-checkpoint`
  inspect checkpoint metadata without building or compiling the model
- `--inspect-decoder-cache`
  inspect persistent decoder-cache location and storage without building or compiling the model
- `--compare-current-architecture`
  with `--build-only --inspect-checkpoint`, compare checkpoint metadata against the current build signature
- `--checkpoint-path PATH`
  choose which checkpoint file to load or write under `model/checkpoints/`
- `--architecture root-context-v1|no-refiner-v1`
  assemble the established baseline or the checkpoint-incompatible mechanical
  variant that exposes the context predictor without the top-level refiner
- `--tokenizer word-v1|bpe-v1|unigram-v1|character-v1|byte-v1`
  select the text unit advanced through the neural model; learned subword
  profiles are fitted deterministically on the selected training partition
- `--tokenizer-vocab-size N`
  set the vocabulary budget for BPE and unigram fitting
- `--tokenizer-normalization NFC|NFKC`
  choose the Unicode normalization policy included in tokenizer identity
- `--tokenizer-max-subword-length N`
  bound candidate piece length for the compact unigram profile
- `--force-retrain`
  ignore an existing checkpoint and retrain from scratch
- `--compile-profile full|fast-solver`
  choose the build profile; `fast-solver` lowers ensemble eval-point counts to reduce solver/setup cost
- `--learned-init-mode random-function|zero-nosolver|seeded-nosolver`
  choose how PES-learned decoded connections are initialized for compile/workflow experiments
- `--learned-init-seed N`
  override the deterministic learned-connection seed (default `42`); changes invalidate decoder reuse and checkpoint compatibility
- `--decoder-cache-mode auto|refresh|off`
  reuse compatible decoder solves, clear and regenerate the active Canvas cache namespace, or bypass cache reads and writes
- `--max-examples N`
  cap how many evaluation examples are processed
- `--max-demo-examples N`
  cap how many demo predictions are printed
- `--top-k N`
  choose how many candidate predictions to show in evaluation, demo output, and interactive mode
- `--generate`
  enable autoregressive generation in interactive mode
- `--max-tokens N`
  limit how many tokens interactive generation may continue for
- `--shell`
  launch the developer runtime shell, which reuses the currently compiled runtime
  for commands like status, prediction, evaluation, and checkpoint reload
- `--probe-mode minimal|debug`
  choose how much build-time probe instrumentation to keep; `minimal` keeps only
  the required prediction probe, while `debug` keeps the richer diagnostic probes
- `--opencl-platform-index N`
  choose which OpenCL platform index to use; defaults to `CANVAS_OPENCL_PLATFORM_INDEX` if set, otherwise `0`
- `--opencl-device-index N`
  choose which device index to use within the selected OpenCL platform; defaults to `CANVAS_OPENCL_DEVICE_INDEX` if set, otherwise `0`
- `--no-telemetry`
  disable telemetry recording and skip writing a `telemetry_*.json` results file for the run
- `--benchmark-repeats N`
  choose how many times `compile-repeat-current` recompiles the current architecture
- `--include-first-run-warmup`
  for `compile-repeat-current`, run one post-compile warmup step per repeat and record its cost
- `--no-eval`
  skip evaluation when using a workflow that would otherwise include it
- `--no-demo`
  skip demo prediction output when using a workflow that would otherwise include it
- `--no-interactive`
  skip the interactive prompt when using a workflow that would otherwise include it

## Interactive Commands

Inside interactive mode, slash commands are supported:

- `/help`
- `/reset`
- `/exit`
- `/quit`

## Developer Shell Commands

Inside the developer shell, slash commands are supported:

- `/help`
  print the available shell commands and their behavior
- `/status`
  show the active checkpoint path, training configuration, compile backend/device,
  and accumulated simulator invocation counters
- `/reset`
  clear the persistent context state so the next prompt starts from a fresh sequence boundary
- `/predict <text>`
  feed the provided text through the current context path and print the next-token candidates
- `/generate <text>`
  feed the provided text through the current context path and continue autoregressively
- `/eval`
  run the standard evaluation routine against the loaded testing set without recompiling
- `/demo`
  print sample next-token predictions from the testing set without recompiling
- `/load`
  reload the configured checkpoint into the current runtime and reset context afterward
- `/exit`
- `/quit`

Bare text in the developer shell is treated as a shorthand prediction request.
Context persists across `/predict`, `/generate`, and bare-text prompts until you
run `/reset`, so sequence boundaries remain explicit.

Telemetry is written locally to `model/results/` as timestamped `telemetry_*.json` files.
These files now include aggregate simulator activity plus explicit
`present_calls`, `reset_context_calls`, and decoder-cache reuse/solve outcomes.
Use `--no-telemetry` to skip this
recording when you want the leanest run possible.

OpenCL selection can also be controlled through environment variables:
- `CANVAS_OPENCL_PLATFORM_INDEX`
- `CANVAS_OPENCL_DEVICE_INDEX`
- `CANVAS_DECODER_CACHE_DIR`

CLI flags take precedence over those environment defaults.

## Deterministic code audit

The repository includes a small audit substrate for collecting static, Git,
dependency, and optional test-coverage facts. It does not apply quality gates or
recommend refactors: the telemetry is evidence for a later human or coding-agent
review of the implementation, callers, tests, and architectural role.

Install the audit-only tools separately so the pinned model dependency set stays
unchanged:

```powershell
.\.venv\Scripts\python.exe -m pip install -r tools/requirements.txt
```

Collect the full initial snapshot, including a test run under branch coverage:

```powershell
.\.venv\Scripts\python.exe -m tools.code_audit collect --coverage
```

Omit `--coverage` for a fast static/Git snapshot. In that mode coverage is
recorded as `not_requested`, never as zero. Collection writes the stable JSON
schema to `.audit/snapshot.json` and a short navigational report to
`.audit/summary.md`. Both are local generated artifacts; copy or rename a JSON
snapshot when you want to keep a baseline.

Retrieve bounded, agent-friendly JSON views without loading the full snapshot:

```powershell
.\.venv\Scripts\python.exe -m tools.code_audit query --view complexity --limit 10
.\.venv\Scripts\python.exe -m tools.code_audit query --view complex-change --limit 10
.\.venv\Scripts\python.exe -m tools.code_audit query --view complex-uncovered --limit 10
.\.venv\Scripts\python.exe -m tools.code_audit query --view dependencies --path model/architecture
.\.venv\Scripts\python.exe -m tools.code_audit query --view coupling --limit 10
.\.venv\Scripts\python.exe -m tools.code_audit query --view complexity --symbol run_application
```

Other views are `change` and `recent`. Combined views expose their simple
selection formula and retain every raw input; they are ordering aids, not risk
or quality scores.

For a before/after refactoring experiment, preserve the first snapshot, collect
again after the change and tests, then compare stable file/symbol identifiers:

```powershell
Copy-Item .audit\snapshot.json .audit\before.json
.\.venv\Scripts\python.exe -m tools.code_audit collect --coverage
.\.venv\Scripts\python.exe -m tools.code_audit compare .audit\before.json .audit\snapshot.json
```

`tools/code_audit.json` defines source roots, exclusions, Git history bounds, coupling
retention, and the coverage test command. The snapshot embeds this configuration,
its hash, tool versions, Git revision and dirty state, analyzed paths, metric
definitions, diagnostics, and explicit degraded states. Application sources and
operational scripts are measured; tests, the audit implementation, virtual
environment, bytecode, checkpoints, and generated result files are excluded.
