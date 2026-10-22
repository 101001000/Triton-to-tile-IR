// RUN: triton-cuda-tile-opt %S/data/rms_gather.tilebc --pass-pipeline="builtin.module(convert-cuda-tile-to-triton,reconcile-unrealized-casts)" | FileCheck %s

// The tool auto-detects cuda_tile bytecode input (the same .tilebc
// cuda-tile-translate emits) and runs the pipeline on the in-memory module.
// This bypasses the bc->mlir text printer, which has no textual form for
// "padding value without mask" loads (ct.gather lowering emits those).

// CHECK-LABEL: tt.func public @_rms_norm_kernel_gather
// This kernel uses plain pointer loads (no views/descriptors), so auto
// mode keeps everything plain. The token-carrying loop's token iter arg
// is dropped and the loop converts to scf.for.
// CHECK: scf.for
// CHECK: tt.load {{.*}} : tensor<1024x!tt.ptr<f16>>
// CHECK: math.fma {{.*}} : tensor<1024xf32>
// CHECK: }
// CHECK: "tt.reduce"({{.*}}) <{axis = 0 : i32}>
// CHECK: math.rsqrt
// Second loop: two loads + masked store.
// CHECK: scf.for
// CHECK: tt.load {{.*}} : tensor<1024x!tt.ptr<f16>>
// CHECK: tt.load {{.*}} : tensor<1024x!tt.ptr<f16>>
// CHECK: tt.store {{.*}}, {{.*}}, {{.*}} : tensor<1024x!tt.ptr<f16>>
// CHECK: }
// CHECK-NOT: make_token
// CHECK-NOT: join_tokens
// CHECK: tt.return
// CHECK-NOT: cuda_tile
