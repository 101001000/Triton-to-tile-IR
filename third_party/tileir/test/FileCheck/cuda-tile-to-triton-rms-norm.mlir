// RUN: triton-cuda-tile-opt %s --pass-pipeline="builtin.module(convert-cuda-tile-to-triton,reconcile-unrealized-casts)" | FileCheck %s

// Test: RMS norm with grid-stride loop. New: reduce (-> tt.reduce with
// combiner region), itof (-> arith.sitofp), rsqrt (-> math.rsqrt),
// get_num_tile_blocks (-> 3x tt.get_num_programs). Auto mode: the weight
// load and the rms store are outside the loop -> plain loads/stores; the
// x accesses are inside the grid-stride loop -> TMA descriptors.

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
    %cst_16_i32 = constant <i32: 16> : tile<i32>
    %blockId_x, %blockId_y, %blockId_z = get_tile_block_id : tile<i32>
    %1 = addi %assume_8, %cst_16_i32 : tile<i32>
    %cst_1_i32_19 = constant <i32: 1> : tile<i32>
    %2 = subi %1, %cst_1_i32_19 : tile<i32>
    %3 = divi %2, %cst_16_i32 signed rounding<negative_inf> : tile<i32>
    %cst_0_i32 = constant <i32: 0> : tile<i32>
    %pview = make_partition_view %tview_16 : partition_view<tile=(1024), padding_value = zero, tensor_view<?xf16, strides=[1]>>
    %tile, %result_token = load_view_tko weak %pview[%cst_0_i32] token = %0 : partition_view<tile=(1024), padding_value = zero, tensor_view<?xf16, strides=[1]>>, tile<i32> -> tile<1024xf16>, token
    %4 = ftof %tile  : tile<1024xf16> -> tile<1024xf32>
    %gridSize_x, %gridSize_y, %gridSize_z = get_num_tile_blocks : tile<i32>
    %cst_0_i32_20 = constant <i32: 0> : tile<i32>
    %pview_21 = make_partition_view %tview : partition_view<tile=(16x1024), padding_value = zero, tensor_view<?x?xf16, strides=[?,1]>>
    %cst_1_f32 = constant <f32: 1.000000e+00> : tile<f32>
    %5 = itof %assume_9 signed  : tile<i32> -> tile<f32>
    %6 = mulf %5, %cst_1_f32  : tile<f32>
    %reshape = reshape %6 : tile<f32> -> tile<1x1xf32>
    %bcast = broadcast %reshape : tile<1x1xf32> -> tile<16x1xf32>
    %cst_f32 = constant <f32: 9.99999974E-6> : tile<16x1xf32>
    %pview_22 = make_partition_view %tview_18 : partition_view<tile=(16), tensor_view<?xf32, strides=[1]>>
    %reshape_23 = reshape %4 : tile<1024xf32> -> tile<1x1024xf32>
    %cst_0_f32 = constant <f32: 0.000000e+00> : tile<1x1024xf32>
    %7 = addf %cst_0_f32, %reshape_23  : tile<1x1024xf32>
    %bcast_24 = broadcast %7 : tile<1x1024xf32> -> tile<16x1024xf32>
    %cst_0_i32_25 = constant <i32: 0> : tile<i32>
    %pview_26 = make_partition_view %tview_14 : partition_view<tile=(16x1024), tensor_view<?x?xf16, strides=[?,1]>>
    for %loopIdx in (%blockId_x to %3, step %gridSize_x) : tile<i32> {
      %tile_27, %result_token_28 = load_view_tko weak %pview_21[%loopIdx, %cst_0_i32_20] token = %0 optimization_hints = <default = {latency = 10}> : partition_view<tile=(16x1024), padding_value = zero, tensor_view<?x?xf16, strides=[?,1]>>, tile<i32> -> tile<16x1024xf16>, token
      %8 = ftof %tile_27  : tile<16x1024xf16> -> tile<16x1024xf32>
      %9 = mulf %8, %8  : tile<16x1024xf32>
      %reduce = reduce %9 dim=1 identities=[0.000000e+00 : f32] : tile<16x1024xf32> -> tile<16xf32>
      (%reduce_lhs: tile<f32>, %reduce_rhs: tile<f32>) {
        %18 = addf %reduce_lhs, %reduce_rhs  : tile<f32>
        yield %18 : tile<f32>
      }
      %reshape_29 = reshape %reduce : tile<16xf32> -> tile<16x1xf32>
      %10 = divf %reshape_29, %bcast  : tile<16x1xf32>
      %11 = addf %10, %cst_f32  : tile<16x1xf32>
      %12 = rsqrt %11 : tile<16x1xf32>
      %reshape_30 = reshape %12 : tile<16x1xf32> -> tile<16xf32>
      %13 = store_view_tko weak %reshape_30, %pview_22[%loopIdx] token = %0 optimization_hints = <default = {allow_tma = false}> : tile<16xf32>, partition_view<tile=(16), tensor_view<?xf32, strides=[1]>>, tile<i32> -> token
      %bcast_31 = broadcast %12 : tile<16x1xf32> -> tile<16x1024xf32>
      %14 = mulf %8, %bcast_31  : tile<16x1024xf32>
      %15 = mulf %14, %bcast_24  : tile<16x1024xf32>
      %16 = ftof %15  : tile<16x1024xf32> -> tile<16x1024xf16>
      %17 = store_view_tko weak %16, %pview_26[%loopIdx, %cst_0_i32_25] token = %0 optimization_hints = <default = {allow_tma = false, latency = 3}> : tile<16x1024xf16>, partition_view<tile=(16x1024), tensor_view<?x?xf16, strides=[?,1]>>, tile<i32> -> token
    }
    return
  }
}

// CHECK-LABEL: tt.func public @_rms_norm_kernel_static_persistent
// In-loop x accesses: TMA descriptors (x, out) + the rms vector — hoisted.
// CHECK: %[[DESCX:.*]] = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%{{.*}}, %{{.*}}] : <f16>, <16x1024xf16>
// CHECK: %[[DESCO:.*]] = tt.make_tensor_descriptor %arg5, [%arg6, %arg7], [%{{.*}}, %{{.*}}] : <f16>, <16x1024xf16>
// CHECK: %[[DESCRMS:.*]] = tt.make_tensor_descriptor %arg13, [%arg14], [%{{.*}}] : <f32>, <16xf32>
// Scalar math: cdiv(N,16) loop bound, N as f32, get_num_programs.
// CHECK: arith.divsi {{.*}}, %{{.*}} : i32
// Out-of-loop weight load: plain masked (auto mode).
// CHECK: tt.load %{{.*}}, %{{.*}}, %{{.*}} : tensor<1024x!tt.ptr<f16>>
// CHECK: %[[GX:.*]] = tt.get_num_programs x : i32
// CHECK: %[[GY:.*]] = tt.get_num_programs y : i32
// CHECK: %[[GZ:.*]] = tt.get_num_programs z : i32
// CHECK: arith.sitofp {{.*}} : i32 to f32
// Grid-stride loop over the rows.
// CHECK: scf.for %[[R:.*]] = {{.*}} to {{.*}} step %[[GX]] : i32 {
// CHECK: %[[X:.*]] = tt.descriptor_load %[[DESCX]][%{{.*}}, %{{.*}}] : !tt.tensordesc<16x1024xf16> -> tensor<16x1024xf16>
// CHECK: %[[SQ:.*]] = arith.mulf %{{.*}}, %{{.*}} : tensor<16x1024xf32>
// Reduce: sum over dim 1 with the addf combiner.
// CHECK: %[[SUM:.*]] = "tt.reduce"(%[[SQ]]) <{axis = 1 : i32}> ({
// CHECK: arith.addf {{.*}} : f32
// CHECK: tt.reduce.return {{.*}} : f32
// CHECK: math.rsqrt
// CHECK: tt.descriptor_store %[[DESCRMS]][%{{.*}}], {{.*}} : !tt.tensordesc<16xf32>, tensor<16xf32>
// CHECK: tt.descriptor_store %[[DESCO]][%{{.*}}, %{{.*}}], {{.*}} : !tt.tensordesc<16x1024xf16>
// CHECK: }
// CHECK: tt.return
// CHECK-NOT: cuda_tile
