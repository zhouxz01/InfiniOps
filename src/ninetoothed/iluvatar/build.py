"""Build the NineToothed Iluvatar CoreX Triton AOT kernel library."""

import importlib.util
from pathlib import Path
import sys

from ninetoothed.backends.materializers import iluvatar_aot

ILUVATAR_OPS = (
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
    "flash_attn_varlen_func",
    "flash_attn_with_kvcache",
)

# BI-V150 (ivcore11) uses 64-lane warps across 16 CUs:
# - chunk_gdr_inv_wu: single-warp avoids intra-CTA multi-warp global a_buf races.
ILUVATAR_KERNEL_OVERRIDES = {
    **{f"chunk_gdr_inv_wu_{dtype}": {"num_warps": 1} for dtype in ("bf16", "fp16")},
}

# Exact CoreX MR(71) SME 128-bit buffer-descriptor row strides (elements) for
# kernels whose C++ supports() contract enforces exact stride & 64B alignment.
_SME_STRIDE_RULES = (
    ("gemm_m16_k1024_", {0: 1024, 1: 1024, 4: 1024, 5: 1024}),
    ("gemm_m16_k1536_", {0: 1536, 1: 1536, 4: 1536, 5: 1536}),
    ("gemm_m16_k4352_", {0: 4352, 1: 4352, 4: 4352, 5: 4352}),
    ("gemm_m16_k5120_", {0: 5120, 1: 5120, 4: 5120, 5: 5120}),
    (
        "decode_split_hd256_",
        {1: 256, 2: 256, 12: 65536, 13: 256, 14: 256, 15: 65536, 16: 256, 17: 256},
    ),
    (
        "prefill_hd256_",
        {1: 256, 2: 256, 15: 65536, 16: 256, 17: 256, 18: 65536, 19: 256, 20: 256},
    ),
)

_SCRATCH_BACKEND_CPP = """
struct ScratchBackend {
  static int current_device() {
    int device = 0;
    check(cudaGetDevice(&device), "cudaGetDevice");
    return device;
  }
  static void sync_stream(void* stream) {
    check(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)),
          "cudaStreamSynchronize");
  }
  static void* allocate(std::size_t bytes) {
    void* ptr = nullptr;
    check(cudaMalloc(&ptr, bytes), "cudaMalloc");
    return ptr;
  }
  static void deallocate(void* ptr) { check(cudaFree(ptr), "cudaFree"); }
  static void deallocate_nothrow(void* ptr) noexcept { (void)cudaFree(ptr); }
};
"""


class _IluvatarSmeExporter(iluvatar_aot._IluvatarAotExporter):
    """CoreX AOT exporter enabling SME 128-bit DMA loads with exact strides."""

    def __init__(self, corex_strides: dict[int, int]):
        self._corex_strides = corex_strides

    def _compile_options(self, num_warps, num_stages):
        options = super()._compile_options(num_warps, num_stages)
        options["use_sme"] = 1
        return options

    def _attributes(self, descriptor, arg_names, constants, divisible_symbols):
        attrs = super()._attributes(
            descriptor, arg_names, constants, divisible_symbols
        )
        attrs.arg_properties["tt.corex_stride"] = dict(self._corex_strides)
        attrs._init_slots()
        return attrs


def _export_iluvatar_tuned(artifact, directory, **kwargs):
    kernel_name = iluvatar_aot._IluvatarAotExporter()._kernel_name(artifact)
    for token, corex_strides in _SME_STRIDE_RULES:
        if token in kernel_name:
            return _IluvatarSmeExporter(corex_strides).export(
                artifact, directory, **kwargs
            )
    return iluvatar_aot.export_iluvatar(artifact, directory, **kwargs)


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

    iluvatar_dir = Path(__file__).resolve().parent
    gemm_recipe = iluvatar_dir / "ops" / "gemm" / "recipe.py"
    local_recipes = iluvatar_dir / "recipes.py"

    def _transform_specs(specs, prefix, dtypes):
        recipes_mod = _load_local_recipe(
            local_recipes, "_infiniops_nt_iluvatar_recipes"
        )
        gemm_mod = _load_local_recipe(gemm_recipe, "_infiniops_nt_iluvatar_gemm")
        tuned = recipes_mod.transform_iluvatar_specs(specs, prefix, dtypes)
        return [*tuned, *gemm_mod.kernel_specs(prefix, dtypes)]

    triton_builder.build_platform(
        Path(argv[1]),
        platform="iluvatar",
        aot_module=iluvatar_aot,
        exporter=_export_iluvatar_tuned,
        op_names=ILUVATAR_OPS,
        build_script=Path(__file__),
        scratch_backend_cpp=_SCRATCH_BACKEND_CPP,
        kernel_overrides=ILUVATAR_KERNEL_OVERRIDES,
        spec_transform=_transform_specs,
        extra_watched=(local_recipes, gemm_recipe),
    )


if __name__ == "__main__":
    main(sys.argv)
