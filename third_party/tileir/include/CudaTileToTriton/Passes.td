#ifndef CUDA_TILE_TO_TRITON_CONVERSION_PASSES
#define CUDA_TILE_TO_TRITON_CONVERSION_PASSES

include "mlir/Pass/PassBase.td"

def ConvertCudaTileToTriton : Pass<"convert-cuda-tile-to-triton", "mlir::ModuleOp"> {
    let summary = "Convert CUDA Tile IR back to the Triton dialect";
    let description = [{
        POC pass that performs the reverse translation of
        `convert-triton-to-cuda-tile`: it rewrites `cuda_tile` operations into
        Triton/arith operations. Currently supports the sum-of-two-tiles
        round trip (iota/reshape/broadcast/offset, loads and stores, addf,
        assume). Token results must be unused; anything else is rejected.
    }];
    let constructor = "mlir::triton::createConvertCudaTileToTritonPass()";
    let dependentDialects = ["mlir::arith::ArithDialect",
                             "mlir::math::MathDialect",
                             "mlir::triton::TritonDialect",
                             "mlir::cuda_tile::CudaTileDialect"];
    let options = [
    Option<"plainLoads", "plain-loads", "bool",
           /*default=*/"false",
           "Lower descriptor (view) loads/stores to plain masked tt.load/"
           "tt.store instead of TMA descriptors. Avoids the per-copy waits "
           "stock Triton inserts for loop-free TMA code, needs no global "
           "scratch allocator, and produces IR any Triton version parses.">,
    Option<"autoPlainLoads", "auto-plain-loads", "bool",
           /*default=*/"true",
           "Choose per access: plain masked loads/stores for view accesses "
           "outside loops (avoids the per-copy TMA wait serialization) and "
           "TMA descriptors for accesses nested in loops (pipelining "
           "friendly). Accesses whose tile exceeds max-tma-tile-bytes use "
           "plain loads even inside loops: stock Triton stages every "
           "descriptor access in shared memory, so huge tiles overflow the "
           "hardware limit. Ignored when plain-loads is set. Pass "
           "auto-plain-loads=false for TMA everywhere.">,
    Option<"maxTmaTileBytes", "max-tma-tile-bytes", "int",
           /*default=*/"32768",
           "Tile size budget (bytes) for lowering a view access to a TMA "
           "descriptor. Accesses with larger tiles fall back to plain "
           "loads/stores, which need no shared memory staging.">,
    Option<"f32DotMode", "f32-dot-mode", "std::string",
           /*default=*/"\"native\"",
           "Lowering for f32/tf32 mmaf ops: 'native' (default, emit f32 "
           "tt.dot), 'bf16x3' (3x bf16 WMMA emulation with ~16-bit mantissa "
           "precision for GPUs without f32/tf32 matrix cores, e.g. RDNA4), "
           "or 'bf16' (single bf16 tt.dot).">
    ];
}

def CudaTileDropTokens : Pass<"cuda-tile-drop-tokens", "mlir::ModuleOp"> {    let summary = "Remove token usage from CUDA Tile IR";
    let description = [{
        Drops the `token=` input from token-ordered loads/stores
        (`load_ptr_tko`/`store_ptr_tko`) and erases `make_token` ops once
        they have no remaining uses. Token *results* are left in place but
        must not be consumed by anything (joins/fences are unsupported):
        Triton IR has no token concept, and program order gives the same
        ordering guarantees.
    }];
    let constructor = "mlir::triton::createCudaTileDropTokensPass()";
    let dependentDialects = ["mlir::cuda_tile::CudaTileDialect"];
}

#endif
