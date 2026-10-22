// RUN: triton-cuda-tile-opt %s --pass-pipeline="builtin.module(convert-cuda-tile-to-triton,reconcile-unrealized-casts)" | FileCheck %s

// Test: silu(x) * y row-wise kernel. Exercises exp2 (-> math.exp2), masked
// loads/stores and unsigned comparisons. exp is represented in CUDA Tile IR
// as exp2(x * log2(e)); the reverse keeps that exact structure. Tokens are
// dropped. Note -x is the stock-Triton subf idiom.

cuda_tile.module @kernels {
  entry @_silu_and_mul_kernel_row_wise_Kt2_A2f16_1v8l0_2t1_p16_A2f16_1v8l0_2t1_p16_I2048_I2048(%arg0: tile<ptr<f16>>, %arg1: tile<i32>, %arg2: tile<i32>, %arg3: tile<i32>, %arg4: tile<i32>, %arg5: tile<ptr<f16>>, %arg6: tile<i32>, %arg7: tile<i32>, %arg8: tile<i32>, %arg9: tile<i32>) optimization_hints=<default = {num_cta_in_cga = 1, num_worker_warps_per_cta = 8}> {
    %0 = make_token : token
    %assume = assume div_by<16>, %arg0 : tile<ptr<f16>>
    %assume_0 = assume div_by<8>, %arg3 : tile<i32>
    %assume_1 = assume div_by<16>, %arg5 : tile<ptr<f16>>
    %assume_2 = assume div_by<8>, %arg8 : tile<i32>
    %cst_2048_i32 = constant <i32: 2048> : tile<2048xi32>
    %cst_1_i64 = constant <i64: 1> : tile<2048xi64>
    %cst_1_i64_3 = constant <i64: 1> : tile<2048xi64>
    %cst_1_i64_4 = constant <i64: 1> : tile<2048xi64>
    %assume_5 = assume bounded<0, ?>, %arg1 : tile<i32>
    %assume_6 = assume bounded<0, ?>, %arg2 : tile<i32>
    %assume_assume = assume bounded<0, ?>, %assume_0 : tile<i32>
    %assume_7 = assume bounded<0, ?>, %arg6 : tile<i32>
    %assume_8 = assume bounded<0, ?>, %arg7 : tile<i32>
    %assume_assume_9 = assume bounded<0, ?>, %assume_2 : tile<i32>
    %blockId_x, %blockId_y, %blockId_z = get_tile_block_id : tile<i32>
    %1 = iota : tile<2048xi32>
    %2 = addi %1, %cst_2048_i32 : tile<2048xi32>
    %3 = exti %blockId_x signed : tile<i32> -> tile<i64>
    %reshape = reshape %3 : tile<i64> -> tile<1xi64>
    %bcast = broadcast %reshape : tile<1xi64> -> tile<2048xi64>
    %4 = exti %assume_5 signed : tile<i32> -> tile<i64>
    %reshape_10 = reshape %4 : tile<i64> -> tile<1xi64>
    %bcast_11 = broadcast %reshape_10 : tile<1xi64> -> tile<2048xi64>
    %5 = cmpi less_than %bcast, %bcast_11, unsigned : tile<2048xi64> -> tile<2048xi1>
    %6 = exti %assume_assume signed : tile<i32> -> tile<i64>
    %reshape_12 = reshape %6 : tile<i64> -> tile<1xi64>
    %bcast_13 = broadcast %reshape_12 : tile<1xi64> -> tile<2048xi64>
    %7 = muli %bcast, %bcast_13 : tile<2048xi64>
    %8 = exti %1 signed : tile<2048xi32> -> tile<2048xi64>
    %9 = exti %assume_6 signed : tile<i32> -> tile<i64>
    %reshape_14 = reshape %9 : tile<i64> -> tile<1xi64>
    %bcast_15 = broadcast %reshape_14 : tile<1xi64> -> tile<2048xi64>
    %10 = cmpi less_than %8, %bcast_15, unsigned : tile<2048xi64> -> tile<2048xi1>
    %11 = andi %5, %10 : tile<2048xi1>
    %12 = muli %8, %cst_1_i64 : tile<2048xi64>
    %13 = addi %7, %12 : tile<2048xi64>
    %reshape_16 = reshape %assume : tile<ptr<f16>> -> tile<1xptr<f16>>
    %bcast_17 = broadcast %reshape_16 : tile<1xptr<f16>> -> tile<2048xptr<f16>>
    %14 = offset %bcast_17, %13 : tile<2048xptr<f16>>, tile<2048xi64> -> tile<2048xptr<f16>>
    %cst_0_f16 = constant <f16: 0.000000e+00> : tile<f16>
    %reshape_18 = reshape %cst_0_f16 : tile<f16> -> tile<1xf16>
    %bcast_19 = broadcast %reshape_18 : tile<1xf16> -> tile<2048xf16>
    %result, %result_token = load_ptr_tko weak %14, %11, %bcast_19 token=%0 : tile<2048xptr<f16>>, tile<2048xi1>, tile<2048xf16> -> tile<2048xf16>, token
    %15 = exti %blockId_x signed : tile<i32> -> tile<i64>
    %reshape_20 = reshape %15 : tile<i64> -> tile<1xi64>
    %bcast_21 = broadcast %reshape_20 : tile<1xi64> -> tile<2048xi64>
    %16 = exti %assume_5 signed : tile<i32> -> tile<i64>
    %reshape_22 = reshape %16 : tile<i64> -> tile<1xi64>
    %bcast_23 = broadcast %reshape_22 : tile<1xi64> -> tile<2048xi64>
    %17 = cmpi less_than %bcast_21, %bcast_23, unsigned : tile<2048xi64> -> tile<2048xi1>
    %18 = exti %assume_assume signed : tile<i32> -> tile<i64>
    %reshape_24 = reshape %18 : tile<i64> -> tile<1xi64>
    %bcast_25 = broadcast %reshape_24 : tile<1xi64> -> tile<2048xi64>
    %19 = muli %bcast_21, %bcast_25 : tile<2048xi64>
    %20 = exti %2 signed : tile<2048xi32> -> tile<2048xi64>
    %21 = exti %assume_6 signed : tile<i32> -> tile<i64>
    %reshape_26 = reshape %21 : tile<i64> -> tile<1xi64>
    %bcast_27 = broadcast %reshape_26 : tile<1xi64> -> tile<2048xi64>
    %22 = cmpi less_than %20, %bcast_27, unsigned : tile<2048xi64> -> tile<2048xi1>
    %23 = andi %17, %22 : tile<2048xi1>
    %24 = muli %20, %cst_1_i64_3 : tile<2048xi64>
    %25 = addi %19, %24 : tile<2048xi64>
    %reshape_28 = reshape %assume : tile<ptr<f16>> -> tile<1xptr<f16>>
    %bcast_29 = broadcast %reshape_28 : tile<1xptr<f16>> -> tile<2048xptr<f16>>
    %26 = offset %bcast_29, %25 : tile<2048xptr<f16>>, tile<2048xi64> -> tile<2048xptr<f16>>
    %cst_0_f16_30 = constant <f16: 0.000000e+00> : tile<f16>
    %reshape_31 = reshape %cst_0_f16_30 : tile<f16> -> tile<1xf16>
    %bcast_32 = broadcast %reshape_31 : tile<1xf16> -> tile<2048xf16>
    %result_33, %result_token_34 = load_ptr_tko weak %26, %23, %bcast_32 token=%0 : tile<2048xptr<f16>>, tile<2048xi1>, tile<2048xf16> -> tile<2048xf16>, token
    %27 = ftof %result  : tile<2048xf16> -> tile<2048xf32>
    %28 = ftof %result_33  : tile<2048xf16> -> tile<2048xf32>
    %29 = negf %27 : tile<2048xf32>
    %cst_f32 = constant <f32: 1.44269502> : tile<f32>
    %reshape_35 = reshape %cst_f32 : tile<f32> -> tile<1xf32>
    %bcast_36 = broadcast %reshape_35 : tile<1xf32> -> tile<2048xf32>
    %30 = mulf %29, %bcast_36  flush_to_zero : tile<2048xf32>
    %31 = exp2 %30 flush_to_zero : tile<2048xf32>
    %cst_1_f32 = constant <f32: 1.000000e+00> : tile<f32>
    %reshape_37 = reshape %cst_1_f32 : tile<f32> -> tile<1xf32>
    %bcast_38 = broadcast %reshape_37 : tile<1xf32> -> tile<2048xf32>
    %32 = addf %bcast_38, %31  : tile<2048xf32>
    %cst_1_f32_39 = constant <f32: 1.000000e+00> : tile<f32>
    %reshape_40 = reshape %cst_1_f32_39 : tile<f32> -> tile<1xf32>
    %bcast_41 = broadcast %reshape_40 : tile<1xf32> -> tile<2048xf32>
    %33 = divf %bcast_41, %32 rounding<approx> flush_to_zero : tile<2048xf32>
    %34 = mulf %27, %33  : tile<2048xf32>
    %35 = mulf %34, %28  : tile<2048xf32>
    %36 = ftof %35  : tile<2048xf32> -> tile<2048xf16>
    %37 = exti %blockId_x signed : tile<i32> -> tile<i64>
    %reshape_42 = reshape %37 : tile<i64> -> tile<1xi64>
    %bcast_43 = broadcast %reshape_42 : tile<1xi64> -> tile<2048xi64>
    %38 = exti %assume_7 signed : tile<i32> -> tile<i64>
    %reshape_44 = reshape %38 : tile<i64> -> tile<1xi64>
    %bcast_45 = broadcast %reshape_44 : tile<1xi64> -> tile<2048xi64>
    %39 = cmpi less_than %bcast_43, %bcast_45, unsigned : tile<2048xi64> -> tile<2048xi1>
    %40 = exti %assume_assume_9 signed : tile<i32> -> tile<i64>
    %reshape_46 = reshape %40 : tile<i64> -> tile<1xi64>
    %bcast_47 = broadcast %reshape_46 : tile<1xi64> -> tile<2048xi64>
    %41 = muli %bcast_43, %bcast_47 : tile<2048xi64>
    %42 = exti %1 signed : tile<2048xi32> -> tile<2048xi64>
    %43 = exti %assume_8 signed : tile<i32> -> tile<i64>
    %reshape_48 = reshape %43 : tile<i64> -> tile<1xi64>
    %bcast_49 = broadcast %reshape_48 : tile<1xi64> -> tile<2048xi64>
    %44 = cmpi less_than %42, %bcast_49, unsigned : tile<2048xi64> -> tile<2048xi1>
    %45 = andi %39, %44 : tile<2048xi1>
    %46 = muli %42, %cst_1_i64_4 : tile<2048xi64>
    %47 = addi %41, %46 : tile<2048xi64>
    %reshape_50 = reshape %assume_1 : tile<ptr<f16>> -> tile<1xptr<f16>>
    %bcast_51 = broadcast %reshape_50 : tile<1xptr<f16>> -> tile<2048xptr<f16>>
    %48 = offset %bcast_51, %47 : tile<2048xptr<f16>>, tile<2048xi64> -> tile<2048xptr<f16>>
    %49 = store_ptr_tko weak %48, %36, %45 token=%0 : tile<2048xptr<f16>>, tile<2048xf16>, tile<2048xi1> -> token
    return
  }
}

// CHECK-LABEL: tt.func public @_silu_and_mul_kernel_row_wise_Kt2_A2f16_1v8l0_2t1_p16_A2f16_1v8l0_2t1_p16_I2048_I2048
// CHECK: %[[ONE:.*]] = arith.constant 1.000000e+00 : f32
// CHECK: %[[LOG2E:.*]] = arith.constant 1.44269502 : f32
// CHECK: %[[Z16:.*]] = arith.constant 0.000000e+00 : f16
// CHECK: tt.get_program_id x : i32
// CHECK: tt.make_range {end = 2048 : i32, start = 0 : i32} : tensor<2048xi32>
// The second load's offsets are iota + 2048 (i.e. the x + n_cols column).
// Masked loads with other=0.0 (i32 offsets, unsigned compares for the mask).
// CHECK: %[[LA:.*]] = tt.load %{{.*}}, %{{.*}}, %{{.*}} : tensor<2048x!tt.ptr<f16>>
// CHECK: %[[LB:.*]] = tt.load %{{.*}}, %{{.*}}, %{{.*}} : tensor<2048x!tt.ptr<f16>>
// CHECK: %[[AF:.*]] = arith.extf %[[LA]] : tensor<2048xf16> to tensor<2048xf32>
// CHECK: %[[BF:.*]] = arith.extf %[[LB]] : tensor<2048xf16> to tensor<2048xf32>
// CHECK: %[[Z32:.*]] = arith.constant dense<0.000000e+00> : tensor<2048xf32>
// CHECK: %[[NEG:.*]] = arith.subf %[[Z32]], %[[AF]] : tensor<2048xf32>
// CHECK: %[[SLOG2E:.*]] = tt.splat %[[LOG2E]] : f32 -> tensor<1xf32>
// CHECK: %[[BLOG2E:.*]] = tt.broadcast %[[SLOG2E]] : tensor<1xf32> -> tensor<2048xf32>
// CHECK: %[[SCALED:.*]] = arith.mulf %[[NEG]], %[[BLOG2E]] : tensor<2048xf32>
// CHECK: %[[EXP2:.*]] = math.exp2 %[[SCALED]] : tensor<2048xf32>
// CHECK: %[[DEN:.*]] = arith.addf {{.*}}, %[[EXP2]] : tensor<2048xf32>
// CHECK: %[[SIG:.*]] = arith.divf {{.*}}, %[[DEN]] : tensor<2048xf32>
// CHECK: %[[SX:.*]] = arith.mulf %[[AF]], %[[SIG]] : tensor<2048xf32>
// CHECK: %[[PROD:.*]] = arith.mulf %[[SX]], %[[BF]] : tensor<2048xf32>
// CHECK: %[[PROD16:.*]] = arith.truncf %[[PROD]] : tensor<2048xf32> to tensor<2048xf16>
// Masked store: tt.store ptr, value, mask
// CHECK: tt.store %{{.*}}, %[[PROD16]], %{{.*}} : tensor<2048x!tt.ptr<f16>>
// CHECK: tt.return
// CHECK-NOT: cuda_tile
