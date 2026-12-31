"""Assemble named semantic architectures and caller-supplied vector graphs."""

from numbers import Integral

from architecture.assembly import AssembledModelResult, assemble_architecture
from architecture.adapters import default_component_registry
from architecture.contracts import ArchitectureBuildContext, validate_vector_dimensions
from architecture.registry import ComponentRegistry
from architecture.spec import ArchitectureSpec
from architecture.variants import DEFAULT_ARCHITECTURE_NAME, architecture_spec
from config import data_defaults, model_defaults
from utils.build_config import (
    DEFAULT_COMPILE_PROFILE_NAME,
    DEFAULT_LEARNED_INIT_MODE,
    DEFAULT_LEARNED_INIT_SEED,
    validate_learned_init_configuration,
)
from utils.probes import DEFAULT_PROBE_MODE, ProbeRegistry


# Preserve the historical public name for callers that import ModelResult.
ModelResult = AssembledModelResult


def Model(
    sub_lengths,
    model_vocab,
    strict=data_defaults.STRICT_VOCAB,
    probe_mode=DEFAULT_PROBE_MODE,
    learned_init_mode=DEFAULT_LEARNED_INIT_MODE,
    learned_init_seed=DEFAULT_LEARNED_INIT_SEED,
    compile_profile_name=DEFAULT_COMPILE_PROFILE_NAME,
    compile_profile_settings=None,
    architecture_name=DEFAULT_ARCHITECTURE_NAME,
):
    """Assemble one validated architecture behind the legacy model facade.

    The default specification reproduces the established root-context path.
    ``sub_lengths`` remains compatibility/telemetry metadata while legacy
    per-component contexts stay deferred.
    """
    probe_registry = ProbeRegistry(mode=probe_mode)
    compile_profile = {
        "name": compile_profile_name,
        "settings": dict(compile_profile_settings or {}),
    }
    context = ArchitectureBuildContext(
        vocab=model_vocab,
        dimensions=model_vocab.dimensions,
        seed=model_defaults.MODEL_SEED,
        strict_vocab=strict,
        probe_registry=probe_registry,
        compile_profile=compile_profile,
        learned_init_mode=learned_init_mode,
        learned_init_seed=learned_init_seed,
    )
    return assemble_architecture(
        architecture_spec(architecture_name),
        context,
        default_component_registry(),
        sub_lengths=sub_lengths,
    )


def build_vector_model(
    spec: ArchitectureSpec,
    registry: ComponentRegistry,
    *,
    dimensions: int,
    seed: int = model_defaults.MODEL_SEED,
    probe_mode: str = DEFAULT_PROBE_MODE,
    learned_init_mode: str = DEFAULT_LEARNED_INIT_MODE,
) -> AssembledModelResult:
    """Assemble a vocabulary-free graph with the usual roles and probes.

    The input and target components must expose their respective runtime
    handles. The primary_memory role names a component and prediction names
    an output port. Each scheduled source can override the shared width with
    its own dimensions parameter.
    """
    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise ValueError("Vector builds require an integer seed")
    seed = int(seed)
    validate_learned_init_configuration(learned_init_mode, seed)
    context = ArchitectureBuildContext(
        vocab=None,
        vocabulary_id=None,
        dimensions=validate_vector_dimensions(dimensions),
        seed=seed,
        strict_vocab=False,
        probe_registry=ProbeRegistry(mode=probe_mode),
        compile_profile={"name": DEFAULT_COMPILE_PROFILE_NAME, "settings": {}},
        learned_init_mode=learned_init_mode,
        learned_init_seed=seed,
    )
    return assemble_architecture(spec, context, registry)
