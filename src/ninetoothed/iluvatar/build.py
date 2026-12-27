"""Generate the single-TU NineToothed Iluvatar Corex kernel library."""

from pathlib import Path
import sys

from ninetoothed.backends.materializers import iluvatar_aot

_SCRATCH_BACKEND_CPP = """
struct ScratchBackend {
  using ContextKey = CUcontext;

  static ContextKey current_context() {
    CUcontext ctx = nullptr;
    check(cuCtxGetCurrent(&ctx), "cuCtxGetCurrent");
    if (!ctx) {
      check(cudaFree(0), "init primary context");
      check(cuCtxGetCurrent(&ctx), "cuCtxGetCurrent");
    }
    return ctx;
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

  static void deallocate(void* ptr) {
    check(cudaFree(ptr), "cudaFree");
  }

  static void deallocate_nothrow(ContextKey ctx, void* ptr) noexcept {
    if (cuCtxPushCurrent(ctx) == CUDA_SUCCESS) {
      (void)cudaFree(ptr);
      CUcontext popped = nullptr;
      (void)cuCtxPopCurrent(&popped);
    }
  }
};
"""

OP_CONFIGS = (
    (
        "convolution",
        {
            "block_m": 64,
            "block_n": 64,
            "block_k": 16,
            "num_warps": 4,
            "num_stages": 2,
            "bias_name_stem": "conv",
            "include_aligned_bias": True,
        },
    ),
    (
        "flash_attn_varlen_func",
        {
            "kv_heads_list": (2, 4),
            "q_tile": 64,
            "kv_tile": 64,
            "num_warps": 8,
            "num_stages": 1,
            "zero_input_strides": False,
            "name_template": "{prefix}_prefill_kv{kv_heads}_{suffix}",
        },
    ),
    (
        "flash_attn_with_kvcache",
        {
            "schedule": "contiguous",
            "kv_heads_list": (2, 4),
            "split_configs": ((4, 2), (16, 4)),
            "merge_warps": 2,
            "include_kv_in_name": True,
            "vision_variant": "declarative",
            "vision_warps": 8,
            "vision_stages": 1,
        },
    ),
    (
        "gelu",
        {
            "block": 1024,
            "num_warps": 4,
            "num_stages": 2,
            "none_name_stem": "gelu",
            "use_divisible": False,
        },
    ),
    (
        "add",
        {
            "broadcast_mode": "flat_2d",
            "broadcast_block": 2048,
            "broadcast_warps": 4,
            "broadcast_stages": 2,
            "broadcast_name_stem": "bias_aligned",
            "include_residual": False,
        },
    ),
    (
        "layer_norm",
        {
            "name_stem": "layer",
            "num_warps": 8,
            "num_stages": 1,
            "use_divisible": False,
        },
    ),
    (
        "rotary_embedding",
        {
            "name_stem": "rope",
            "num_warps": 1,
            "num_stages": 1,
            "shared_shape_symbols": True,
            "zero_aux_strides": False,
            "use_aligned_inputs": False,
            "constexpr_head_stride": True,
            "divisible_strides": False,
        },
    ),
    (
        "fused_add_rms_norm",
        {
            "num_warps": 4,
            "num_stages": 1,
        },
    ),
    (
        "reshape_and_cache_flash",
        {
            "num_warps": 1,
            "num_stages": 1,
        },
    ),
)


_SME_STRIDE_RULES = (
    ("gemm_m16_k1792_", 1792),
    ("gemm_m16_k3584_", 3584),
    ("gemm_m16_k9472_", 9472),
    ("gemm_m32_k1792_", 1792),
    ("gemm_m32_k3584_", 3584),
    ("gemm_m32_k9472_", 9472),
)


class _IluvatarSmeExporter(iluvatar_aot._IluvatarAotExporter):
    """CoreX AOT exporter enabling SME 128-bit DMA loads with exact strides."""

    def __init__(self, corex_stride: int):
        self._corex_stride = corex_stride

    def _compile_options(self, num_warps, num_stages):
        options = super()._compile_options(num_warps, num_stages)
        options["use_sme"] = 1
        return options

    def _attributes(self, descriptor, arg_names, constants, divisible_symbols):
        attrs = super()._attributes(descriptor, arg_names, constants, divisible_symbols)
        stride_map = {0: self._corex_stride, 1: self._corex_stride}
        for idx, name in enumerate(arg_names):
            if name in ("a_s0", "w_s0"):
                stride_map[idx] = self._corex_stride
        attrs.arg_properties["tt.corex_stride"] = stride_map
        attrs._init_slots()
        return attrs


def _export_iluvatar_tuned(artifact, directory, **kwargs):
    kernel_name = iluvatar_aot._IluvatarAotExporter()._kernel_name(artifact)
    for token, corex_stride in _SME_STRIDE_RULES:
        if token in kernel_name:
            return _IluvatarSmeExporter(corex_stride).export(
                artifact, directory, **kwargs
            )
    return iluvatar_aot.export_iluvatar(artifact, directory, **kwargs)


def main(argv: list[str]) -> None:
    if len(argv) != 2:
        raise SystemExit(f"Usage: `{argv[0]} <output-dir>`.")

    nt_root = Path(__file__).resolve().parent.parent
    if str(nt_root) not in sys.path:
        sys.path.insert(0, str(nt_root))
    import triton_builder

    ops = Path(__file__).resolve().parent / "ops"
    gemm_recipe_path = ops / "gemm" / "recipe.py"
    prefill_path = ops / "flash_attn_varlen_func" / "recipe.py"
    decode_path = ops / "flash_attn_with_kvcache" / "recipe.py"

    def _tune_specs(specs, prefix, dtypes):
        gemm_mod = triton_builder.load_recipe_file(
            gemm_recipe_path, "_infiniops_nt_iluvatar_gemm"
        )
        prefill = triton_builder.load_recipe_file(
            prefill_path, "_infiniops_nt_iluvatar_prefill"
        )
        decode = triton_builder.load_recipe_file(
            decode_path, "_infiniops_nt_iluvatar_decode"
        )
        tuned = [
            decode.guarded_decode(prefill.guarded_prefill(spec, prefix), prefix)
            for spec in specs
        ]
        return [*tuned, *gemm_mod.kernel_specs(prefix, dtypes)]

    triton_builder.build_platform(
        Path(argv[1]),
        platform="iluvatar",
        aot_module=iluvatar_aot,
        exporter=_export_iluvatar_tuned,
        op_configs=OP_CONFIGS,
        build_script=Path(__file__),
        scratch_backend_cpp=_SCRATCH_BACKEND_CPP,
        spec_transform=_tune_specs,
        extra_watched=(gemm_recipe_path, prefill_path, decode_path),
    )


if __name__ == "__main__":
    main(sys.argv)
