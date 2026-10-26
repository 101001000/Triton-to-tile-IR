// RUN: triton-cuda-tile-opt %s --pass-pipeline="builtin.module(convert-cuda-tile-to-triton,reconcile-unrealized-casts)" | FileCheck %s

// Softmax row kernel (grid-stride over rows, token-carrying loop, f32).
// New: maxf in the max-reduce combiner (-> arith.maximumf). The -inf
// identity constant (0xFF800000) is a reduce artifact and is dropped.

cuda_tile.module @kernels {
  entry @_softmax_kernel_Kt2_A2f32_1v4l0_2t1_p16_A2f32_1v4l0_2t1_p16_I4096_I1024_I1024(%arg0: tile<ptr<f32>>, %arg1: tile<i32>, %arg2: tile<i32>, %arg3: tile<i32>, %arg4: tile<i32>, %arg5: tile<ptr<f32>>, %arg6: tile<i32>, %arg7: tile<i32>, %arg8: tile<i32>, %arg9: tile<i32>) optimization_hints=<default = {occupancy = 4}> {
    %0 = make_token : token
    %assume = assume div_by<16>, %arg0 : tile<ptr<f32>>
    %assume_0 = assume div_by<4>, %arg3 : tile<i32>
    %assume_1 = assume div_by<16>, %arg5 : tile<ptr<f32>>
    %assume_2 = assume div_by<4>, %arg8 : tile<i32>
    %cst_1_i64 = constant <i64: 1> : tile<1024xi64>
    %cst_1_i64_3 = constant <i64: 1> : tile<1024xi64>
    %assume_4 = assume bounded<0, ?>, %arg1 : tile<i32>
    %assume_5 = assume bounded<0, ?>, %arg2 : tile<i32>
    %assume_assume = assume bounded<0, ?>, %assume_0 : tile<i32>
    %assume_6 = assume bounded<0, ?>, %arg6 : tile<i32>
    %assume_7 = assume bounded<0, ?>, %arg7 : tile<i32>
    %assume_assume_8 = assume bounded<0, ?>, %assume_2 : tile<i32>
    %cst_4096_i32 = constant <i32: 4096> : tile<i32>
    %blockId_x, %blockId_y, %blockId_z = get_tile_block_id : tile<i32>
    %gridSize_x, %gridSize_y, %gridSize_z = get_num_tile_blocks : tile<i32>
    %1 = iota : tile<1024xi32>
    %cst_f32 = constant <f32: 0xFF800000> : tile<f32>
    %2 = exti %assume_6 signed : tile<i32> -> tile<i64>
    %reshape = reshape %2 : tile<i64> -> tile<1xi64>
    %bcast = broadcast %reshape : tile<1xi64> -> tile<1024xi64>
    %3 = exti %assume_assume_8 signed : tile<i32> -> tile<i64>
    %reshape_9 = reshape %3 : tile<i64> -> tile<1xi64>
    %bcast_10 = broadcast %reshape_9 : tile<1xi64> -> tile<1024xi64>
    %4 = exti %1 signed : tile<1024xi32> -> tile<1024xi64>
    %5 = exti %assume_7 signed : tile<i32> -> tile<i64>
    %reshape_11 = reshape %5 : tile<i64> -> tile<1xi64>
    %bcast_12 = broadcast %reshape_11 : tile<1xi64> -> tile<1024xi64>
    %6 = cmpi less_than %4, %bcast_12, unsigned : tile<1024xi64> -> tile<1024xi1>
    %7 = muli %4, %cst_1_i64 : tile<1024xi64>
    %reshape_13 = reshape %assume_1 : tile<ptr<f32>> -> tile<1xptr<f32>>
    %bcast_14 = broadcast %reshape_13 : tile<1xptr<f32>> -> tile<1024xptr<f32>>
    %reshape_15 = reshape %cst_f32 : tile<f32> -> tile<1xf32>
    %bcast_16 = broadcast %reshape_15 : tile<1xf32> -> tile<1024xf32>
    %8 = exti %assume_4 signed : tile<i32> -> tile<i64>
    %reshape_17 = reshape %8 : tile<i64> -> tile<1xi64>
    %bcast_18 = broadcast %reshape_17 : tile<1xi64> -> tile<1024xi64>
    %9 = exti %assume_assume signed : tile<i32> -> tile<i64>
    %reshape_19 = reshape %9 : tile<i64> -> tile<1xi64>
    %bcast_20 = broadcast %reshape_19 : tile<1xi64> -> tile<1024xi64>
    %10 = exti %1 signed : tile<1024xi32> -> tile<1024xi64>
    %11 = exti %assume_5 signed : tile<i32> -> tile<i64>
    %reshape_21 = reshape %11 : tile<i64> -> tile<1xi64>
    %bcast_22 = broadcast %reshape_21 : tile<1xi64> -> tile<1024xi64>
    %12 = cmpi less_than %10, %bcast_22, unsigned : tile<1024xi64> -> tile<1024xi1>
    %13 = muli %10, %cst_1_i64_3 : tile<1024xi64>
    %reshape_23 = reshape %assume : tile<ptr<f32>> -> tile<1xptr<f32>>
    %bcast_24 = broadcast %reshape_23 : tile<1xptr<f32>> -> tile<1024xptr<f32>>
    %for = for %loopIdx in (%blockId_x to %cst_4096_i32, step %gridSize_x) : tile<i32> iter_values(%iterArg0 = %0) -> (token) {
      %14 = exti %loopIdx signed : tile<i32> -> tile<i64>
      %reshape_25 = reshape %14 : tile<i64> -> tile<1xi64>
      %bcast_26 = broadcast %reshape_25 : tile<1xi64> -> tile<1024xi64>
      %15 = cmpi less_than %bcast_26, %bcast, unsigned : tile<1024xi64> -> tile<1024xi1>
      %16 = muli %bcast_26, %bcast_10 : tile<1024xi64>
      %17 = andi %15, %6 : tile<1024xi1>
      %18 = addi %16, %7 : tile<1024xi64>
      %19 = offset %bcast_14, %18 : tile<1024xptr<f32>>, tile<1024xi64> -> tile<1024xptr<f32>>
      %result, %result_token = load_ptr_tko weak %19, %17, %bcast_16 token=%0 : tile<1024xptr<f32>>, tile<1024xi1>, tile<1024xf32> -> tile<1024xf32>, token
      %reduce = reduce %result dim=0 identities=[0xFF800000 : f32] : tile<1024xf32> -> tile<f32>
      (%reduce_lhs: tile<f32>, %reduce_rhs: tile<f32>) {
        %30 = maxf %reduce_lhs, %reduce_rhs : tile<f32>
        yield %30 : tile<f32>
      }
      %reshape_27 = reshape %reduce : tile<f32> -> tile<1xf32>
      %bcast_28 = broadcast %reshape_27 : tile<1xf32> -> tile<1024xf32>
      %20 = subf %result, %bcast_28  : tile<1024xf32>
      %21 = exp %20 rounding<approx> : tile<1024xf32>
      %reduce_29 = reduce %21 dim=0 identities=[0.000000e+00 : f32] : tile<1024xf32> -> tile<f32>
      (%reduce_lhs: tile<f32>, %reduce_rhs: tile<f32>) {
        %30 = addf %reduce_lhs, %reduce_rhs  : tile<f32>
        yield %30 : tile<f32>
      }
      %reshape_30 = reshape %reduce_29 : tile<f32> -> tile<1xf32>
      %bcast_31 = broadcast %reshape_30 : tile<1xf32> -> tile<1024xf32>
      %22 = divf %21, %bcast_31 rounding<approx> flush_to_zero : tile<1024xf32>
      %23 = exti %loopIdx signed : tile<i32> -> tile<i64>
      %reshape_32 = reshape %23 : tile<i64> -> tile<1xi64>
      %bcast_33 = broadcast %reshape_32 : tile<1xi64> -> tile<1024xi64>
      %24 = cmpi less_than %bcast_33, %bcast_18, unsigned : tile<1024xi64> -> tile<1024xi1>
      %25 = muli %bcast_33, %bcast_20 : tile<1024xi64>
      %26 = andi %24, %12 : tile<1024xi1>
      %27 = addi %25, %13 : tile<1024xi64>
      %28 = offset %bcast_24, %27 : tile<1024xptr<f32>>, tile<1024xi64> -> tile<1024xptr<f32>>
      %29 = store_ptr_tko weak %28, %22, %26 token=%iterArg0 : tile<1024xptr<f32>>, tile<1024xf32>, tile<1024xi1> -> token
      continue %29 : token
    }
    return
  }
}

// CHECK-LABEL: tt.func public @_softmax_kernel_Kt2_A2f32_1v4l0_2t1_p16
// CHECK: scf.for
// Masked load with -inf padding (other).
// CHECK: tt.load %{{.*}}, %{{.*}}, %{{.*}} : tensor<1024x!tt.ptr<f32>>
// Max reduce: combiner is arith.maximumf.
// CHECK: "tt.reduce"({{.*}}) <{axis = 0 : i32}> ({
// CHECK: arith.maxnumf {{.*}} : f32
// CHECK: tt.reduce.return
// CHECK: arith.subf
// CHECK: math.exp
// Sum reduce: combiner is arith.addf.
// CHECK: "tt.reduce"({{.*}}) <{axis = 0 : i32}> ({
// CHECK: arith.addf {{.*}} : f32
// CHECK: tt.reduce.return
// CHECK: arith.divf
// Masked store.
// CHECK: tt.store {{.*}}, {{.*}}, {{.*}} : tensor<1024x!tt.ptr<f32>>
// CHECK: }
// CHECK: tt.return
// CHECK-NOT: cuda_tile
// CHECK-NOT: make_token
// CHECK-NOT: join_tokens
