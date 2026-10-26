// RUN: triton-cuda-tile-opt %s --pass-pipeline="builtin.module(convert-cuda-tile-to-triton,reconcile-unrealized-casts)" | FileCheck %s

// Chunked softmax: NESTED token loops — the inner store loop carries a
// token whose result feeds the outer loop's `continue`. Dropping the
// continue's token operands breaks that cycle so both loops convert.

cuda_tile.module @kernels {
  entry @_softmax_kernel_chunked_Kt2_A2f32_1v4l0_2t1_p16_A2f32_1v4l0_2t1_p16_I4096_I1024_I1024(%arg0: tile<ptr<f32>>, %arg1: tile<i32>, %arg2: tile<i32>, %arg3: tile<i32>, %arg4: tile<i32>, %arg5: tile<ptr<f32>>, %arg6: tile<i32>, %arg7: tile<i32>, %arg8: tile<i32>, %arg9: tile<i32>) optimization_hints=<default = {occupancy = 4}> {
    %0 = make_token : token
    %assume = assume div_by<16>, %arg0 : tile<ptr<f32>>
    %assume_0 = assume div_by<4>, %arg3 : tile<i32>
    %assume_1 = assume div_by<16>, %arg5 : tile<ptr<f32>>
    %assume_2 = assume div_by<4>, %arg8 : tile<i32>
    %cst_1_i64 = constant <i64: 1> : tile<1024xi64>
    %cst_1_i64_3 = constant <i64: 1> : tile<1024xi64>
    %cst_1_i64_4 = constant <i64: 1> : tile<1024xi64>
    %cst_1_i64_5 = constant <i64: 1> : tile<1024xi64>
    %assume_6 = assume bounded<0, ?>, %arg1 : tile<i32>
    %assume_7 = assume bounded<0, ?>, %arg2 : tile<i32>
    %assume_assume = assume bounded<0, ?>, %assume_0 : tile<i32>
    %assume_8 = assume bounded<0, ?>, %arg6 : tile<i32>
    %assume_9 = assume bounded<0, ?>, %arg7 : tile<i32>
    %assume_assume_10 = assume bounded<0, ?>, %assume_2 : tile<i32>
    %cst_4096_i32 = constant <i32: 4096> : tile<i32>
    %cst_1024_i32 = constant <i32: 1024> : tile<i32>
    %blockId_x, %blockId_y, %blockId_z = get_tile_block_id : tile<i32>
    %gridSize_x, %gridSize_y, %gridSize_z = get_num_tile_blocks : tile<i32>
    %cst_f32 = constant <f32: 0xFF800000> : tile<1xf32>
    %cst_0_f32 = constant <f32: 0.000000e+00> : tile<1xf32>
    %cst_1_i32 = constant <i32: 1> : tile<i32>
    %1 = iota : tile<1024xi32>
    %cst_0_i32 = constant <i32: 0> : tile<i32>
    %cst_1_i32_11 = constant <i32: 1> : tile<i32>
    %cst_f32_12 = constant <f32: 0xFF800000> : tile<f32>
    %2 = exti %assume_8 signed : tile<i32> -> tile<i64>
    %reshape = reshape %2 : tile<i64> -> tile<1xi64>
    %bcast = broadcast %reshape : tile<1xi64> -> tile<1024xi64>
    %3 = exti %assume_assume_10 signed : tile<i32> -> tile<i64>
    %reshape_13 = reshape %3 : tile<i64> -> tile<1xi64>
    %bcast_14 = broadcast %reshape_13 : tile<1xi64> -> tile<1024xi64>
    %4 = exti %assume_9 signed : tile<i32> -> tile<i64>
    %reshape_15 = reshape %4 : tile<i64> -> tile<1xi64>
    %bcast_16 = broadcast %reshape_15 : tile<1xi64> -> tile<1024xi64>
    %reshape_17 = reshape %assume_1 : tile<ptr<f32>> -> tile<1xptr<f32>>
    %bcast_18 = broadcast %reshape_17 : tile<1xptr<f32>> -> tile<1024xptr<f32>>
    %reshape_19 = reshape %cst_f32_12 : tile<f32> -> tile<1xf32>
    %bcast_20 = broadcast %reshape_19 : tile<1xf32> -> tile<1024xf32>
    %cst_0_i32_21 = constant <i32: 0> : tile<i32>
    %cst_1_i32_22 = constant <i32: 1> : tile<i32>
    %cst_f32_23 = constant <f32: 0xFF800000> : tile<f32>
    %5 = exti %assume_8 signed : tile<i32> -> tile<i64>
    %reshape_24 = reshape %5 : tile<i64> -> tile<1xi64>
    %bcast_25 = broadcast %reshape_24 : tile<1xi64> -> tile<1024xi64>
    %6 = exti %assume_assume_10 signed : tile<i32> -> tile<i64>
    %reshape_26 = reshape %6 : tile<i64> -> tile<1xi64>
    %bcast_27 = broadcast %reshape_26 : tile<1xi64> -> tile<1024xi64>
    %7 = exti %assume_9 signed : tile<i32> -> tile<i64>
    %reshape_28 = reshape %7 : tile<i64> -> tile<1xi64>
    %bcast_29 = broadcast %reshape_28 : tile<1xi64> -> tile<1024xi64>
    %reshape_30 = reshape %assume_1 : tile<ptr<f32>> -> tile<1xptr<f32>>
    %bcast_31 = broadcast %reshape_30 : tile<1xptr<f32>> -> tile<1024xptr<f32>>
    %reshape_32 = reshape %cst_f32_23 : tile<f32> -> tile<1xf32>
    %bcast_33 = broadcast %reshape_32 : tile<1xf32> -> tile<1024xf32>
    %cst_1_f32 = constant <f32: 1.000000e+00> : tile<f32>
    %reshape_34 = reshape %cst_1_f32 : tile<f32> -> tile<1xf32>
    %cst_0_i32_35 = constant <i32: 0> : tile<i32>
    %cst_1_i32_36 = constant <i32: 1> : tile<i32>
    %cst_f32_37 = constant <f32: 0xFF800000> : tile<f32>
    %8 = exti %assume_8 signed : tile<i32> -> tile<i64>
    %reshape_38 = reshape %8 : tile<i64> -> tile<1xi64>
    %bcast_39 = broadcast %reshape_38 : tile<1xi64> -> tile<1024xi64>
    %9 = exti %assume_assume_10 signed : tile<i32> -> tile<i64>
    %reshape_40 = reshape %9 : tile<i64> -> tile<1xi64>
    %bcast_41 = broadcast %reshape_40 : tile<1xi64> -> tile<1024xi64>
    %10 = exti %assume_9 signed : tile<i32> -> tile<i64>
    %reshape_42 = reshape %10 : tile<i64> -> tile<1xi64>
    %bcast_43 = broadcast %reshape_42 : tile<1xi64> -> tile<1024xi64>
    %reshape_44 = reshape %assume_1 : tile<ptr<f32>> -> tile<1xptr<f32>>
    %bcast_45 = broadcast %reshape_44 : tile<1xptr<f32>> -> tile<1024xptr<f32>>
    %reshape_46 = reshape %cst_f32_37 : tile<f32> -> tile<1xf32>
    %bcast_47 = broadcast %reshape_46 : tile<1xf32> -> tile<1024xf32>
    %11 = exti %assume_6 signed : tile<i32> -> tile<i64>
    %reshape_48 = reshape %11 : tile<i64> -> tile<1xi64>
    %bcast_49 = broadcast %reshape_48 : tile<1xi64> -> tile<1024xi64>
    %12 = exti %assume_assume signed : tile<i32> -> tile<i64>
    %reshape_50 = reshape %12 : tile<i64> -> tile<1xi64>
    %bcast_51 = broadcast %reshape_50 : tile<1xi64> -> tile<1024xi64>
    %13 = exti %assume_7 signed : tile<i32> -> tile<i64>
    %reshape_52 = reshape %13 : tile<i64> -> tile<1xi64>
    %bcast_53 = broadcast %reshape_52 : tile<1xi64> -> tile<1024xi64>
    %reshape_54 = reshape %assume : tile<ptr<f32>> -> tile<1xptr<f32>>
    %bcast_55 = broadcast %reshape_54 : tile<1xptr<f32>> -> tile<1024xptr<f32>>
    %for = for %loopIdx in (%blockId_x to %cst_4096_i32, step %gridSize_x) : tile<i32> iter_values(%iterArg0 = %0) -> (token) {
      %14 = exti %loopIdx signed : tile<i32> -> tile<i64>
      %reshape_56 = reshape %14 : tile<i64> -> tile<1xi64>
      %bcast_57 = broadcast %reshape_56 : tile<1xi64> -> tile<1024xi64>
      %15 = cmpi less_than %bcast_57, %bcast, unsigned : tile<1024xi64> -> tile<1024xi1>
      %16 = muli %bcast_57, %bcast_14 : tile<1024xi64>
      %for_58 = for %loopIdx_70 in (%cst_0_i32 to %cst_1_i32, step %cst_1_i32_11) : tile<i32> iter_values(%iterArg0_71 = %cst_f32) -> (tile<1xf32>) {
        %27 = muli %loopIdx_70, %cst_1024_i32 : tile<i32>
        %reshape_72 = reshape %27 : tile<i32> -> tile<1xi32>
        %bcast_73 = broadcast %reshape_72 : tile<1xi32> -> tile<1024xi32>
        %28 = addi %bcast_73, %1 : tile<1024xi32>
        %29 = exti %28 signed : tile<1024xi32> -> tile<1024xi64>
        %30 = cmpi less_than %29, %bcast_16, unsigned : tile<1024xi64> -> tile<1024xi1>
        %31 = andi %15, %30 : tile<1024xi1>
        %32 = muli %29, %cst_1_i64 : tile<1024xi64>
        %33 = addi %16, %32 : tile<1024xi64>
        %34 = offset %bcast_18, %33 : tile<1024xptr<f32>>, tile<1024xi64> -> tile<1024xptr<f32>>
        %result, %result_token = load_ptr_tko weak %34, %31, %bcast_20 token=%0 : tile<1024xptr<f32>>, tile<1024xi1>, tile<1024xf32> -> tile<1024xf32>, token
        %reduce = reduce %result dim=0 identities=[0xFF800000 : f32] : tile<1024xf32> -> tile<f32>
        (%reduce_lhs: tile<f32>, %reduce_rhs: tile<f32>) {
          %36 = maxf %reduce_lhs, %reduce_rhs : tile<f32>
          yield %36 : tile<f32>
        }
        %reshape_74 = reshape %reduce : tile<f32> -> tile<1xf32>
        %35 = maxf %iterArg0_71, %reshape_74 : tile<1xf32>
        continue %35 : tile<1xf32>
      }
      %17 = exti %loopIdx signed : tile<i32> -> tile<i64>
      %reshape_59 = reshape %17 : tile<i64> -> tile<1xi64>
      %bcast_60 = broadcast %reshape_59 : tile<1xi64> -> tile<1024xi64>
      %18 = cmpi less_than %bcast_60, %bcast_25, unsigned : tile<1024xi64> -> tile<1024xi1>
      %19 = muli %bcast_60, %bcast_27 : tile<1024xi64>
      %bcast_61 = broadcast %for_58 : tile<1xf32> -> tile<1024xf32>
      %for_62 = for %loopIdx_70 in (%cst_0_i32_21 to %cst_1_i32, step %cst_1_i32_22) : tile<i32> iter_values(%iterArg0_71 = %cst_0_f32) -> (tile<1xf32>) {
        %27 = muli %loopIdx_70, %cst_1024_i32 : tile<i32>
        %reshape_72 = reshape %27 : tile<i32> -> tile<1xi32>
        %bcast_73 = broadcast %reshape_72 : tile<1xi32> -> tile<1024xi32>
        %28 = addi %bcast_73, %1 : tile<1024xi32>
        %29 = exti %28 signed : tile<1024xi32> -> tile<1024xi64>
        %30 = cmpi less_than %29, %bcast_29, unsigned : tile<1024xi64> -> tile<1024xi1>
        %31 = andi %18, %30 : tile<1024xi1>
        %32 = muli %29, %cst_1_i64_3 : tile<1024xi64>
        %33 = addi %19, %32 : tile<1024xi64>
        %34 = offset %bcast_31, %33 : tile<1024xptr<f32>>, tile<1024xi64> -> tile<1024xptr<f32>>
        %result, %result_token = load_ptr_tko weak %34, %31, %bcast_33 token=%0 : tile<1024xptr<f32>>, tile<1024xi1>, tile<1024xf32> -> tile<1024xf32>, token
        %35 = subf %result, %bcast_61  : tile<1024xf32>
        %36 = exp %35 rounding<approx> : tile<1024xf32>
        %reduce = reduce %36 dim=0 identities=[0.000000e+00 : f32] : tile<1024xf32> -> tile<f32>
        (%reduce_lhs: tile<f32>, %reduce_rhs: tile<f32>) {
          %38 = addf %reduce_lhs, %reduce_rhs  : tile<f32>
          yield %38 : tile<f32>
        }
        %reshape_74 = reshape %reduce : tile<f32> -> tile<1xf32>
        %37 = addf %iterArg0_71, %reshape_74  : tile<1xf32>
        continue %37 : tile<1xf32>
      }
      %20 = divf %reshape_34, %for_62 rounding<approx> flush_to_zero : tile<1xf32>
      %21 = exti %loopIdx signed : tile<i32> -> tile<i64>
      %reshape_63 = reshape %21 : tile<i64> -> tile<1xi64>
      %bcast_64 = broadcast %reshape_63 : tile<1xi64> -> tile<1024xi64>
      %22 = cmpi less_than %bcast_64, %bcast_39, unsigned : tile<1024xi64> -> tile<1024xi1>
      %23 = muli %bcast_64, %bcast_41 : tile<1024xi64>
      %bcast_65 = broadcast %for_58 : tile<1xf32> -> tile<1024xf32>
      %bcast_66 = broadcast %20 : tile<1xf32> -> tile<1024xf32>
      %24 = exti %loopIdx signed : tile<i32> -> tile<i64>
      %reshape_67 = reshape %24 : tile<i64> -> tile<1xi64>
      %bcast_68 = broadcast %reshape_67 : tile<1xi64> -> tile<1024xi64>
      %25 = cmpi less_than %bcast_68, %bcast_49, unsigned : tile<1024xi64> -> tile<1024xi1>
      %26 = muli %bcast_68, %bcast_51 : tile<1024xi64>
      %for_69 = for %loopIdx_70 in (%cst_0_i32_35 to %cst_1_i32, step %cst_1_i32_36) : tile<i32> iter_values(%iterArg0_71 = %iterArg0) -> (token) {
        %27 = muli %loopIdx_70, %cst_1024_i32 : tile<i32>
        %reshape_72 = reshape %27 : tile<i32> -> tile<1xi32>
        %bcast_73 = broadcast %reshape_72 : tile<1xi32> -> tile<1024xi32>
        %28 = addi %bcast_73, %1 : tile<1024xi32>
        %29 = exti %28 signed : tile<1024xi32> -> tile<1024xi64>
        %30 = cmpi less_than %29, %bcast_43, unsigned : tile<1024xi64> -> tile<1024xi1>
        %31 = andi %22, %30 : tile<1024xi1>
        %32 = muli %29, %cst_1_i64_4 : tile<1024xi64>
        %33 = addi %23, %32 : tile<1024xi64>
        %34 = offset %bcast_45, %33 : tile<1024xptr<f32>>, tile<1024xi64> -> tile<1024xptr<f32>>
        %result, %result_token = load_ptr_tko weak %34, %31, %bcast_47 token=%0 : tile<1024xptr<f32>>, tile<1024xi1>, tile<1024xf32> -> tile<1024xf32>, token
        %35 = subf %result, %bcast_65  : tile<1024xf32>
        %36 = exp %35 rounding<approx> : tile<1024xf32>
        %37 = mulf %36, %bcast_66  : tile<1024xf32>
        %38 = exti %28 signed : tile<1024xi32> -> tile<1024xi64>
        %39 = cmpi less_than %38, %bcast_53, unsigned : tile<1024xi64> -> tile<1024xi1>
        %40 = andi %25, %39 : tile<1024xi1>
        %41 = muli %38, %cst_1_i64_5 : tile<1024xi64>
        %42 = addi %26, %41 : tile<1024xi64>
        %43 = offset %bcast_55, %42 : tile<1024xptr<f32>>, tile<1024xi64> -> tile<1024xptr<f32>>
        %44 = store_ptr_tko weak %43, %37, %40 token=%iterArg0_71 : tile<1024xptr<f32>>, tile<1024xf32>, tile<1024xi1> -> token
        continue %44 : token
      }
      continue %for_69 : token
    }
    return
  }
}

// CHECK-LABEL: tt.func public @_softmax_kernel_chunked_Kt2_A2f32_1v4l0_2t1_p16
// CHECK: scf.for
// CHECK: scf.for
// CHECK: tt.load {{.*}} : tensor<1024x!tt.ptr<f32>>
// CHECK: arith.maxnumf
// CHECK: scf.for
// CHECK: tt.load {{.*}} : tensor<1024x!tt.ptr<f32>>
// CHECK: math.exp
// CHECK: scf.for
// CHECK: tt.load {{.*}} : tensor<1024x!tt.ptr<f32>>
// CHECK: tt.store {{.*}}, {{.*}}, {{.*}} : tensor<1024x!tt.ptr<f32>>
// CHECK: }
// CHECK: }
// CHECK: tt.return
// CHECK-NOT: cuda_tile
// CHECK-NOT: make_token
// CHECK-NOT: join_tokens
