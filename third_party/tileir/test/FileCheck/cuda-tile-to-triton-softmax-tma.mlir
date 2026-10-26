// RUN: triton-cuda-tile-opt %s --pass-pipeline="builtin.module(convert-cuda-tile-to-triton,reconcile-unrealized-casts)" | FileCheck %s

// TMA softmax: the input partition view pads with neg_inf. Triton
// descriptors only pad with zero, so this access must lower to a plain
// masked tt.load with other=-inf (what the original Triton wrote). The
// output store has no padding and stays a descriptor (1KB tile -> TMA).

cuda_tile.module @kernels {
  entry @_softmax_kernel_tma_Kt2_A2f32_1v4l0_2t1_p16_A2f32_1v4l0_2t1_p16_I4096_I1024_I1024(%arg0: tile<ptr<f32>>, %arg1: tile<i32>, %arg2: tile<i32>, %arg3: tile<i32>, %arg4: tile<i32>, %arg5: tile<ptr<f32>>, %arg6: tile<i32>, %arg7: tile<i32>, %arg8: tile<i32>, %arg9: tile<i32>) optimization_hints=<default = {occupancy = 2}> {
    %0 = make_token : token
    %assume = assume div_by<16>, %arg0 : tile<ptr<f32>>
    %assume_0 = assume div_by<4>, %arg3 : tile<i32>
    %assume_1 = assume div_by<16>, %arg5 : tile<ptr<f32>>
    %assume_2 = assume div_by<4>, %arg8 : tile<i32>
    %cst_1_i32 = constant <i32: 1> : tile<i32>
    %cst_1_i32_3 = constant <i32: 1> : tile<i32>
    %assume_4 = assume bounded<0, ?>, %arg1 : tile<i32>
    %assume_5 = assume bounded<0, ?>, %arg2 : tile<i32>
    %assume_assume = assume bounded<0, ?>, %assume_0 : tile<i32>
    %assume_assume_assume = assume div_by<4>, %assume_assume : tile<i32>
    %tview = make_tensor_view %assume, shape = [%assume_4, %assume_5], strides = [%assume_assume_assume, 1] : tile<i32> -> tensor_view<?x?xf32, strides=[?,1]>
    %assume_6 = assume bounded<0, ?>, %arg6 : tile<i32>
    %assume_7 = assume bounded<0, ?>, %arg7 : tile<i32>
    %assume_assume_8 = assume bounded<0, ?>, %assume_2 : tile<i32>
    %assume_assume_assume_9 = assume div_by<4>, %assume_assume_8 : tile<i32>
    %tview_10 = make_tensor_view %assume_1, shape = [%assume_6, %assume_7], strides = [%assume_assume_assume_9, 1] : tile<i32> -> tensor_view<?x?xf32, strides=[?,1]>
    %cst_4096_i32 = constant <i32: 4096> : tile<i32>
    %blockId_x, %blockId_y, %blockId_z = get_tile_block_id : tile<i32>
    %gridSize_x, %gridSize_y, %gridSize_z = get_num_tile_blocks : tile<i32>
    %cst_0_i32 = constant <i32: 0> : tile<i32>
    %pview = make_partition_view %tview_10 : partition_view<tile=(1x1024), padding_value = neg_inf, tensor_view<?x?xf32, strides=[?,1]>>
    %cst_0_i32_11 = constant <i32: 0> : tile<i32>
    %pview_12 = make_partition_view %tview : partition_view<tile=(1x1024), tensor_view<?x?xf32, strides=[?,1]>>
    for %loopIdx in (%blockId_x to %cst_4096_i32, step %gridSize_x) : tile<i32> {
      %tile, %result_token = load_view_tko weak %pview[%loopIdx, %cst_0_i32] token = %0 : partition_view<tile=(1x1024), padding_value = neg_inf, tensor_view<?x?xf32, strides=[?,1]>>, tile<i32> -> tile<1x1024xf32>, token
      %reduce = reduce %tile dim=1 identities=[0xFF800000 : f32] : tile<1x1024xf32> -> tile<1xf32>
      (%reduce_lhs: tile<f32>, %reduce_rhs: tile<f32>) {
        %5 = maxf %reduce_lhs, %reduce_rhs : tile<f32>
        yield %5 : tile<f32>
      }
      %reshape = reshape %reduce : tile<1xf32> -> tile<1x1xf32>
      %bcast = broadcast %reshape : tile<1x1xf32> -> tile<1x1024xf32>
      %1 = subf %tile, %bcast  : tile<1x1024xf32>
      %2 = exp %1 rounding<approx> : tile<1x1024xf32>
      %reduce_13 = reduce %2 dim=1 identities=[0.000000e+00 : f32] : tile<1x1024xf32> -> tile<1xf32>
      (%reduce_lhs: tile<f32>, %reduce_rhs: tile<f32>) {
        %5 = addf %reduce_lhs, %reduce_rhs  : tile<f32>
        yield %5 : tile<f32>
      }
      %reshape_14 = reshape %reduce_13 : tile<1xf32> -> tile<1x1xf32>
      %bcast_15 = broadcast %reshape_14 : tile<1x1xf32> -> tile<1x1024xf32>
      %3 = divf %2, %bcast_15 rounding<approx> flush_to_zero : tile<1x1024xf32>
      %4 = store_view_tko weak %3, %pview_12[%loopIdx, %cst_0_i32_11] token = %0 : tile<1x1024xf32>, partition_view<tile=(1x1024), tensor_view<?x?xf32, strides=[?,1]>>, tile<i32> -> token
    }
    return
  }
}

// CHECK-LABEL: tt.func public @_softmax_kernel_tma_Kt2_A2f32_1v4l0_2t1_p16
// Output store: 1x1024 f32 = 4KB -> TMA descriptor (in loop), hoisted.
// CHECK: %[[DESCO:.*]] = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%{{.*}}, %{{.*}}] : <f32>, <1x1024xf32>
// The neg_inf-padded input load is a PLAIN masked load: address from the
// view's base/shape/strides, mask from bounds checks, other = -inf.
// CHECK-NOT: tt.descriptor_load
// CHECK: scf.for
// CHECK: %[[NEG:.*]] = arith.constant 0xFF800000 : f32
// CHECK: %[[NEGS:.*]] = tt.splat %[[NEG]] : f32 -> tensor<1x1024xf32>
// CHECK: tt.load %{{.*}}, %{{.*}}, %[[NEGS]] : tensor<1x1024x!tt.ptr<f32>>
// CHECK: "tt.reduce"({{.*}}) <{axis = 1 : i32}> ({
// CHECK: arith.maxnumf {{.*}} : f32
// CHECK: tt.reduce.return
// CHECK: math.exp
// CHECK: "tt.reduce"({{.*}}) <{axis = 1 : i32}> ({
// CHECK: tt.descriptor_store %[[DESCO]][%{{.*}}, %{{.*}}], {{.*}} : !tt.tensordesc<1x1024xf32>, tensor<1x1024xf32>
// CHECK: }
// CHECK: tt.return
// CHECK-NOT: cuda_tile
