// RUN: triton-cuda-tile-opt %s --pass-pipeline="builtin.module(convert-cuda-tile-to-triton{auto-plain-loads=false},reconcile-unrealized-casts)" | FileCheck %s

// Test: TMA-descriptor matmul round trip. The kernel uses tensor views,
// partition views, load_view_tko/store_view_tko (-> tt.make_tensor_desc +
// tt.descriptor_load/store), mmaf (-> tt.dot), a for loop (-> scf.for) and
// the grouped-pid scalar math. Tokens are dropped. divi with
// rounding<positive_inf> is emitted as the stock-Triton cdiv idiom
// (x + y - 1) / y; other divisions become arith.divsi.

cuda_tile.module @kernels {
  entry @_matmul_kernel_Kt2_A2f16_1v8l0_2t1_p16_A2f16_1v8l0_2t1_p16_A2f16_1v8l0_2t1_p16_I128_I64_I64(%arg0: tile<ptr<f16>>, %arg1: tile<i32>, %arg2: tile<i32>, %arg3: tile<i32>, %arg4: tile<i32>, %arg5: tile<ptr<f16>>, %arg6: tile<i32>, %arg7: tile<i32>, %arg8: tile<i32>, %arg9: tile<i32>, %arg10: tile<ptr<f16>>, %arg11: tile<i32>, %arg12: tile<i32>, %arg13: tile<i32>, %arg14: tile<i32>) optimization_hints=<default = {}> {
    %0 = make_token : token
    %assume = assume div_by<16>, %arg0 : tile<ptr<f16>>
    %assume_0 = assume div_by<8>, %arg3 : tile<i32>
    %assume_1 = assume div_by<16>, %arg5 : tile<ptr<f16>>
    %assume_2 = assume div_by<8>, %arg8 : tile<i32>
    %assume_3 = assume div_by<16>, %arg10 : tile<ptr<f16>>
    %assume_4 = assume div_by<8>, %arg13 : tile<i32>
    %cst_1_i32 = constant <i32: 1> : tile<i32>
    %cst_1_i32_5 = constant <i32: 1> : tile<i32>
    %cst_1_i32_6 = constant <i32: 1> : tile<i32>
    %assume_7 = assume bounded<0, ?>, %arg1 : tile<i32>
    %assume_8 = assume bounded<0, ?>, %arg2 : tile<i32>
    %assume_assume = assume bounded<0, ?>, %assume_0 : tile<i32>
    %assume_assume_assume = assume div_by<8>, %assume_assume : tile<i32>
    %tview = make_tensor_view %assume, shape = [%assume_7, %assume_8], strides = [%assume_assume_assume, 1] : tile<i32> -> tensor_view<?x?xf16, strides=[?,1]>
    %assume_9 = assume bounded<0, ?>, %arg6 : tile<i32>
    %assume_10 = assume bounded<0, ?>, %arg7 : tile<i32>
    %assume_assume_11 = assume bounded<0, ?>, %assume_2 : tile<i32>
    %assume_assume_assume_12 = assume div_by<8>, %assume_assume_11 : tile<i32>
    %tview_13 = make_tensor_view %assume_1, shape = [%assume_9, %assume_10], strides = [%assume_assume_assume_12, 1] : tile<i32> -> tensor_view<?x?xf16, strides=[?,1]>
    %assume_14 = assume bounded<0, ?>, %arg11 : tile<i32>
    %assume_15 = assume bounded<0, ?>, %arg12 : tile<i32>
    %assume_assume_16 = assume bounded<0, ?>, %assume_4 : tile<i32>
    %assume_assume_assume_17 = assume div_by<8>, %assume_assume_16 : tile<i32>
    %tview_18 = make_tensor_view %assume_3, shape = [%assume_14, %assume_15], strides = [%assume_assume_assume_17, 1] : tile<i32> -> tensor_view<?x?xf16, strides=[?,1]>
    %cst_128_i32 = constant <i32: 128> : tile<i32>
    %cst_64_i32 = constant <i32: 64> : tile<i32>
    %cst_8_i32 = constant <i32: 8> : tile<i32>
    %blockId_x, %blockId_y, %blockId_z = get_tile_block_id : tile<i32>
    %1 = divi %assume_7, %cst_128_i32 signed rounding<positive_inf> : tile<i32>
    %2 = divi %assume_10, %cst_64_i32 signed rounding<positive_inf> : tile<i32>
    %3 = muli %cst_8_i32, %2 : tile<i32>
    %4 = divi %blockId_x, %3 signed rounding<negative_inf> : tile<i32>
    %5 = muli %4, %cst_8_i32 : tile<i32>
    %6 = subi %1, %5 : tile<i32>
    %7 = mini %6, %cst_8_i32 signed : tile<i32>
    %8 = remi %blockId_x, %7 signed : tile<i32>
    %cst_0_i32 = constant <i32: 0> : tile<i32>
    %9 = cmpi less_than %8, %cst_0_i32, signed : tile<i32> -> tile<i1>
    %10 = cmpi less_than %7, %cst_0_i32, signed : tile<i32> -> tile<i1>
    %11 = xori %9, %10 : tile<i1>
    %12 = cmpi not_equal %8, %cst_0_i32, signed : tile<i32> -> tile<i1>
    %13 = andi %11, %12 : tile<i1>
    %14 = addi %8, %7 : tile<i32>
    %15 = select %13, %14, %8 : tile<i1>, tile<i32>
    %16 = addi %5, %15 : tile<i32>
    %17 = remi %blockId_x, %3 signed : tile<i32>
    %cst_0_i32_19 = constant <i32: 0> : tile<i32>
    %18 = cmpi less_than %17, %cst_0_i32_19, signed : tile<i32> -> tile<i1>
    %19 = cmpi less_than %3, %cst_0_i32_19, signed : tile<i32> -> tile<i1>
    %20 = xori %18, %19 : tile<i1>
    %21 = cmpi not_equal %17, %cst_0_i32_19, signed : tile<i32> -> tile<i1>
    %22 = andi %20, %21 : tile<i1>
    %23 = addi %17, %3 : tile<i32>
    %24 = select %22, %23, %17 : tile<i1>, tile<i32>
    %25 = divi %24, %7 signed rounding<negative_inf> : tile<i32>
    %pview = make_partition_view %tview : partition_view<tile=(128x64), tensor_view<?x?xf16, strides=[?,1]>>
    %26:2 = get_index_space_shape %pview : partition_view<tile=(128x64), tensor_view<?x?xf16, strides=[?,1]>> -> tile<i32>
    %cst_0_f32 = constant <f32: 0.000000e+00> : tile<128x64xf32>
    %cst_0_i32_20 = constant <i32: 0> : tile<i32>
    %cst_1_i32_21 = constant <i32: 1> : tile<i32>
    %pview_22 = make_partition_view %tview : partition_view<tile=(128x64), padding_value = zero, tensor_view<?x?xf16, strides=[?,1]>>
    %pview_23 = make_partition_view %tview_13 : partition_view<tile=(64x64), padding_value = zero, tensor_view<?x?xf16, strides=[?,1]>>
    %for = for %loopIdx in (%cst_0_i32_20 to %26#1, step %cst_1_i32_21) : tile<i32> iter_values(%iterArg0 = %cst_0_f32) -> (tile<128x64xf32>) {
      %tile, %result_token = load_view_tko weak %pview_22[%16, %loopIdx] token = %0 : partition_view<tile=(128x64), padding_value = zero, tensor_view<?x?xf16, strides=[?,1]>>, tile<i32> -> tile<128x64xf16>, token
      %tile_25, %result_token_26 = load_view_tko weak %pview_23[%loopIdx, %25] token = %0 : partition_view<tile=(64x64), padding_value = zero, tensor_view<?x?xf16, strides=[?,1]>>, tile<i32> -> tile<64x64xf16>, token
      %29 = mmaf %tile, %tile_25, %iterArg0 : tile<128x64xf16>, tile<64x64xf16>, tile<128x64xf32>
      continue %29 : tile<128x64xf32>
    }
    %27 = ftof %for  : tile<128x64xf32> -> tile<128x64xf16>
    %pview_24 = make_partition_view %tview_18 : partition_view<tile=(128x64), tensor_view<?x?xf16, strides=[?,1]>>
    %28 = store_view_tko weak %27, %pview_24[%16, %25] token = %0 : tile<128x64xf16>, partition_view<tile=(128x64), tensor_view<?x?xf16, strides=[?,1]>>, tile<i32> -> token
    return
  }
}

// The descriptors: A is MxK with block 128x64 (base arg0, shape [arg1, arg2],
// stride arg3), B is KxN with block 64x64 (base arg5, shape [arg6, arg7],
// stride arg8), C is MxN with block 128x64 (base arg10, shape [arg11, arg12],
// stride arg13). Strides widen to i64; the unit stride is a 1 : i64 constant.
// CHECK: %[[SA:.*]] = arith.extsi %arg3 : i32 to i64
// CHECK: %[[ONE64A:.*]] = arith.constant 1 : i64
// CHECK: %[[DESCA:.*]] = tt.make_tensor_descriptor %arg0, [%arg1, %arg2], [%[[SA]], %[[ONE64A]]] : <f16>, <128x64xf16>
// CHECK: %[[SB:.*]] = arith.extsi %arg8 : i32 to i64
// CHECK: %[[ONE64B:.*]] = arith.constant 1 : i64
// CHECK: %[[DESCB:.*]] = tt.make_tensor_descriptor %arg5, [%arg6, %arg7], [%[[SB]], %[[ONE64B]]] : <f16>, <64x64xf16>
// CHECK: %[[SC:.*]] = arith.extsi %arg13 : i32 to i64
// CHECK: %[[ONE64C:.*]] = arith.constant 1 : i64
// CHECK: %[[DESCC:.*]] = tt.make_tensor_descriptor %arg10, [%arg11, %arg12], [%[[SC]], %[[ONE64C]]] : <f16>, <128x64xf16>

// Grid math: program ids and the ceil/floor divisions of the pid grouping.
// CHECK: tt.get_program_id x : i32
// CHECK: arith.minsi
// The K-loop upper bound is cdiv(K, 64): (K + 63) / 64.
// CHECK: %[[KM1:.*]] = arith.addi %arg2, %{{.*}} : i32
// CHECK: %[[KDIV:.*]] = arith.divsi %[[KM1]], %{{.*}} : i32

// The main loop with accumulator, descriptor loads and the dot.
// CHECK: scf.for %[[K:.*]] = %{{.*}} to %[[KDIV]] step %{{.*}} iter_args(%[[ACC:.*]] = {{.*}}) -> (tensor<128x64xf32>) : i32 {
// CHECK:   %[[OA:.*]] = arith.muli %{{.*}}, %{{.*}} : i32
// CHECK:   %[[OK:.*]] = arith.muli %[[K]], %{{.*}} : i32
// CHECK:   %[[LA:.*]] = tt.descriptor_load %[[DESCA]][%[[OA]], %[[OK]]] : !tt.tensordesc<128x64xf16> -> tensor<128x64xf16>
// CHECK:   %[[OB0:.*]] = arith.muli %[[K]], %{{.*}} : i32
// CHECK:   %[[OB1:.*]] = arith.muli %{{.*}}, %{{.*}} : i32
// CHECK:   %[[LB:.*]] = tt.descriptor_load %[[DESCB]][%[[OB0]], %[[OB1]]] : !tt.tensordesc<64x64xf16> -> tensor<64x64xf16>
// CHECK:   %[[DOT:.*]] = tt.dot %[[LA]], %[[LB]], %[[ACC]]
// CHECK:   scf.yield %[[DOT]] : tensor<128x64xf32>
// CHECK: }
// CHECK: arith.truncf {{.*}} : tensor<128x64xf32> to tensor<128x64xf16>
// CHECK: %[[OC0:.*]] = arith.muli %{{.*}}, %{{.*}} : i32
// CHECK: %[[OC1:.*]] = arith.muli %{{.*}}, %{{.*}} : i32
// CHECK: tt.descriptor_store %[[DESCC]][%[[OC0]], %[[OC1]]], {{.*}} : !tt.tensordesc<128x64xf16>, tensor<128x64xf16>
// CHECK: tt.return
// CHECK-NOT: cuda_tile
