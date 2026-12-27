"""Build the NineToothed Hygon HIP Triton AOT kernel library."""

import ast
import importlib.util
from pathlib import Path
import sys

from ninetoothed.backends.materializers import hygon_aot

HYGON_OPS = (
    "causal_conv1d",
    "chunk_gated_delta_rule",
    "recurrent_gated_delta_rule",
    "fused_gated_delta_net_gating",
    "upsample_bilinear2d",
    "fused_add_rms_norm",
    "rms_norm",
    "silu_and_mul",
    "silu",
    "mul",
    "flash_attn_with_kvcache",
    "gemm",
)

# Streaming-read tensor parameter prefixes that benefit from L1-bypass
# (`cache_modifier=".cg"` -> AMDGCN `glc`) on BW1000 (gfx936).
_CG_STREAMING_RULES = (
    ("gemv_1stage_", ("w",)),
    ("gemv_narrow_", ("w",)),
    ("decode_split_hd256_", ("k_cache", "v_cache")),
    ("recurrent_gdr_", ("state",)),
)

_SCRATCH_BACKEND_CPP = """
struct ScratchBackend {
  static int current_device() {
    int device = 0;
    check(hipGetDevice(&device), "hipGetDevice");
    return device;
  }
  static void sync_stream(void* stream) {
    check(hipStreamSynchronize(static_cast<hipStream_t>(stream)),
          "hipStreamSynchronize");
  }
  static void* allocate(std::size_t bytes) {
    void* ptr = nullptr;
    check(hipMalloc(&ptr, bytes), "hipMalloc");
    return ptr;
  }
  static void deallocate(void* ptr) { check(hipFree(ptr), "hipFree"); }
  static void deallocate_nothrow(void* ptr) noexcept { (void)hipFree(ptr); }
};
"""


def _collect_pointer_aliases(tree: ast.AST, targets: tuple[str, ...]) -> set[str]:
    """Trace SSA pointer arithmetic variables derived from `targets`."""
    derived: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            for target in targets:
                if node.id == target or node.id.startswith(f"{target}_"):
                    derived.add(node.id)
    assigns: list[tuple[str, ast.AST]] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, (ast.Name, ast.BinOp))
        ):
            assigns.append((node.targets[0].id, node.value))
    changed = True
    while changed:
        changed = False
        for dst, val in assigns:
            if dst in derived:
                continue
            if any(isinstance(c, ast.Name) and c.id in derived for c in ast.walk(val)):
                derived.add(dst)
                changed = True
    return derived


def _expr_uses_derived(node: ast.AST, derived: set[str]) -> bool:
    return any(isinstance(c, ast.Name) and c.id in derived for c in ast.walk(node))


class _HygonCgAotExporter(hygon_aot._HygonAotExporter):
    """Hygon AOT exporter adding `cache_modifier='.cg'` to streaming loads."""

    def __init__(self, target_tensors: tuple[str, ...]):
        self._target_tensors = target_tensors

    def _kernel_source(self, artifact):
        source = super()._kernel_source(artifact)
        tree = ast.parse(source)
        derived = _collect_pointer_aliases(tree, self._target_tensors)
        patched = 0
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (
                isinstance(func, ast.Attribute)
                and func.attr == "load"
                and isinstance(func.value, ast.Name)
                and func.value.id == "tl"
            ):
                continue
            if not node.args or not _expr_uses_derived(node.args[0], derived):
                continue
            if any(kw.arg == "cache_modifier" for kw in node.keywords):
                continue
            node.keywords.append(
                ast.keyword(arg="cache_modifier", value=ast.Constant(".cg"))
            )
            patched += 1
        if patched == 0:
            raise ValueError(
                f"Expected at least one streaming tl.load for {self._target_tensors} "
                f"in {artifact.kernel_name}"
            )
        ast.fix_missing_locations(tree)
        return ast.unparse(tree) + "\n"


def _export_hygon_tuned(artifact, directory, **kwargs):
    kernel_name = hygon_aot._HygonAotExporter()._kernel_name(artifact)
    for token, targets in _CG_STREAMING_RULES:
        if token in kernel_name:
            return _HygonCgAotExporter(targets).export(artifact, directory, **kwargs)
    return hygon_aot.export_hygon(artifact, directory, **kwargs)


def _load_local_recipe(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def main(argv):
    if len(argv) != 2:
        raise SystemExit(f"Usage: `{argv[0]} <output-dir>`.")

    ninetoothed_root = Path(__file__).resolve().parent.parent
    if str(ninetoothed_root) not in sys.path:
        sys.path.insert(0, str(ninetoothed_root))

    import triton_builder

    local_recipes = Path(__file__).resolve().parent / "recipes.py"

    def _transform_specs(specs, prefix, dtypes):
        recipes_mod = _load_local_recipe(local_recipes, "_infiniops_nt_hygon_recipes")
        return recipes_mod.transform_hygon_specs(specs, prefix, dtypes)

    triton_builder.build_platform(
        Path(argv[1]),
        platform="hygon",
        aot_module=hygon_aot,
        exporter=_export_hygon_tuned,
        op_names=HYGON_OPS,
        build_script=Path(__file__),
        scratch_backend_cpp=_SCRATCH_BACKEND_CPP,
        spec_transform=_transform_specs,
        extra_watched=(local_recipes,),
    )


if __name__ == "__main__":
    main(sys.argv)
