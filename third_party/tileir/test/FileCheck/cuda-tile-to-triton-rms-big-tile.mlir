// RUN: triton-cuda-tile-opt %s --pass-pipeline="builtin.module(convert-cuda-tile-to-triton,reconcile-unrealized-casts)" | FileCheck %s

// RMS norm with a 4x8192 f16 tile (64 KB). Stock Triton stages every TMA
// descriptor access in shared memory: x load + out store = 128 KB, over the
// hardware limit, so the auto heuristic must fall back to plain loads for
// oversized tiles regardless of the loop nesting.

cuda_tile.module @kernels {
  entry @_rms_norm_kernel_static_persistent_Kt2_A2f16_1v8l0_2t1_p16_A2f16_1v8l0_2t1_p16_A1f16_1t1_p16_A1f32_1t1_p16_I16_I1024_F3ee4f8b588e368f1_F0000000000000000(%arg0: tile<ptr<f16>>, %arg1: tile<i32>, %arg2: tile<i32>, %arg3: tile<i32>, %arg4: tile<i32>, %arg5: tile<ptr<f16>>, %arg6: tile<i32>, %arg7: tile<i32>, %arg8: tile<i32>, %arg9: tile<i32>, %arg10: tile<ptr<f16>>, %arg11: tile<i32>, %arg12: tile<i32>, %arg13: tile<ptr<f32>>, %arg14: tile<i32>, %arg15: tile<i32>) optimization_hints=<default = {}> {
    %0 = make_token : token
    %assume = assume div_by<16>, %arg0 : tile<ptr<f16>>
    %assume_0 = assume div_by<8>, %arg3 : tile<i32>
    %assume_1 = assume div_by<16>, %arg5 : tile<ptr<f16>>
    %assume_2 = assume div_by<8>, %arg8 : tile<i32>
    %assume_3 = assume div_by<16>, %arg10 : tile<ptr<f16>>
    %assume_4 = assume div_by<16>, %arg13 : tile<ptr<f32>>
    %cst_1_i32 = constant <i32: 1> : tile<i32>
    %cst_1_i32_5 = constant <i32: 1> : tile<i32>
    %cst_1_i32_6 = constant <i32: 1> : tile<i32>
    %cst_1_i32_7 = constant <i32: 1> : tile<i32>
    %assume_8 = assume bounded<0, ?>, %arg1 : tile<i32>
    %assume_9 = assume bounded<0, ?>, %arg2 : tile<i32>
    %assume_assume = assume bounded<0, ?>, %assume_0 : tile<i32>
    %assume_assume_assume = assume div_by<8>, %assume_assume : tile<i32>
    %tview = make_tensor_view %assume, shape = [%assume_8, %assume_9], strides = [%assume_assume_assume, 1] : tile<i32> -> tensor_view<?x?xf16, strides=[?,1]>
    %assume_10 = assume bounded<0, ?>, %arg6 : tile<i32>
    %assume_11 = assume bounded<0, ?>, %arg7 : tile<i32>
    %assume_assume_12 = assume bounded<0, ?>, %assume_2 : tile<i32>
    %assume_assume_assume_13 = assume div_by<8>, %assume_assume_12 : tile<i32>
    %tview_14 = make_tensor_view %assume_1, shape = [%assume_10, %assume_11], strides = [%assume_assume_assume_13, 1] : tile<i32> -> tensor_view<?x?xf16, strides=[?,1]>
    %assume_15 = assume bounded<0, ?>, %arg11 : tile<i32>
    %tview_16 = make_tensor_view %assume_3, shape = [%assume_15], strides = [1] : tile<i32> -> tensor_view<?xf16, strides=[1]>
    %assume_17 = assume bounded<0, ?>, %arg14 : tile<i32>
    %tview_18 = make_tensor_view %assume_4, shape = [%assume_17], strides = [1] : tile<i32> -> tensor_view<?xf32, strides=[1]>
    %cst_16_i32 = constant <i32: 4> : tile<i32>
    %blockId_x, %blockId_y, %blockId_z = get_tile_block_id : tile<i32>
    %1 = addi %assume_8, %cst_16_i32 : tile<i32>
    %cst_1_i32_19 = constant <i32: 1> : tile<i32>
    %2 = subi %1, %cst_1_i32_19 : tile<i32>
    %3 = divi %2, %cst_16_i32 signed rounding<negative_inf> : tile<i32>
    %cst_0_i32 = constant <i32: 0> : tile<i32>
    %pview = make_partition_view %tview_16 : partition_view<tile=(8192), padding_value = zero, tensor_view<?xf16, strides=[1]>>
    %tile, %result_token = load_view_tko weak %pview[%cst_0_i32] token = %0 : partition_view<tile=(8192), padding_value = zero, tensor_view<?xf16, strides=[1]>>, tile<i32> -> tile<8192xf16>, token
    %4 = ftof %tile  : tile<8192xf16> -> tile<8192xf32>
    %gridSize_x, %gridSize_y, %gridSize_z = get_num_tile_blocks : tile<i32>
    %cst_0_i32_20 = constant <i32: 0> : tile<i32>
    %pview_21 = make_partition_view %tview : partition_view<tile=(4x8192), padding_value = zero, tensor_view<?x?xf16, strides=[?,1]>>
    %cst_1_f32 = constant <f32: 1.000000e+00> : tile<f32>
    %5 = itof %assume_9 signed  : tile<i32> -> tile<f32>
    %6 = mulf %5, %cst_1_f32  : tile<f32>
    %reshape = reshape %6 : tile<f32> -> tile<1x1xf32>
    %bcast = broadcast %reshape : tile<1x1xf32> -> tile<4x1xf32>
    %cst_f32 = constant <f32: 9.99999974E-6> : tile<4x1xf32>
    %pview_22 = make_partition_view %tview_18 : partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>
    %reshape_23 = reshape %4 : tile<8192xf32> -> tile<1x8192xf32>
    %cst_0_f32 = constant <f32: 0.000000e+00> : tile<1x8192xf32>
    %7 = addf %cst_0_f32, %reshape_23  : tile<1x8192xf32>
    %bcast_24 = broadcast %7 : tile<1x8192xf32> -> tile<4x8192xf32>
    %cst_0_i32_25 = constant <i32: 0> : tile<i32>
    %pview_26 = make_partition_view %tview_14 : partition_view<tile=(4x8192), tensor_view<?x?xf16, strides=[?,1]>>
    for %loopIdx in (%blockId_x to %3, step %gridSize_x) : tile<i32> {
      %tile_27, %result_token_28 = load_view_tko weak %pview_21[%loopIdx, %cst_0_i32_20] token = %0 optimization_hints = <default = {latency = 10}> : partition_view<tile=(4x8192), padding_value = zero, tensor_view<?x?xf16, strides=[?,1]>>, tile<i32> -> tile<4x8192xf16>, token
      %8 = ftof %tile_27  : tile<4x8192xf16> -> tile<4x8192xf32>
      %9 = mulf %8, %8  : tile<4x8192xf32>
      %reduce = reduce %9 dim=1 identities=[0.000000e+00 : f32] : tile<4x8192xf32> -> tile<4xf32>
      (%reduce_lhs: tile<f32>, %reduce_rhs: tile<f32>) {
        %18 = addf %reduce_lhs, %reduce_rhs  : tile<f32>
        yield %18 : tile<f32>
      }
      %reshape_29 = reshape %reduce : tile<4xf32> -> tile<4x1xf32>
      %10 = divf %reshape_29, %bcast  : tile<4x1xf32>
      %11 = addf %10, %cst_f32  : tile<4x1xf32>
      %12 = rsqrt %11 : tile<4x1xf32>
      %reshape_30 = reshape %12 : tile<4x1xf32> -> tile<4xf32>
      %13 = store_view_tko weak %reshape_30, %pview_22[%loopIdx] token = %0 optimization_hints = <default = {allow_tma = false}> : tile<4xf32>, partition_view<tile=(4), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
      %bcast_31 = broadcast %12 : tile<4x1xf32> -> tile<4x8192xf32>
      %14 = mulf %8, %bcast_31  : tile<4x8192xf32>
      %15 = mulf %14, %bcast_24  : tile<4x8192xf32>
      %16 = ftof %15  : tile<4x8192xf32> -> tile<4x8192xf16>
      %17 = store_view_tko weak %16, %pview_26[%loopIdx, %cst_0_i32_25] token = %0 optimization_hints = <default = {allow_tma = false, latency = 3}> : tile<4x8192xf16>, partition_view<tile=(4x8192), tensor_view<?x?xf16, strides=[?,1]>>, tile<i32> -> token
    }
    return
  }
}


// The 64 KB x/out tiles are plain (too big for TMA smem staging); the tiny
// 4xf32 rms store (16 B) stays a TMA descriptor, and the 16 KB weight load
// is outside the loop so auto makes it plain too.
// CHECK: tt.make_tensor_descriptor %arg13, [%arg14], [%{{.*}}] : <f32>, <4xf32>
// CHECK-NOT: tt.descriptor_load
// CHECK-NOT: tt.descriptor_store
// CHECK: tt.load {{.*}} : tensor<8192x!tt.ptr<f16>>
// CHECK: scf.for
// CHECK: tt.load {{.*}} : tensor<4x8192x!tt.ptr<f16>>
// CHECK: tt.descriptor_store {{.*}} : !tt.tensordesc<4xf32>, tensor<4xf32>
// CHECK: tt.store {{.*}}, {{.*}}, {{.*}} : tensor<4x8192x!tt.ptr<f16>>
// CHECK: tt.return
