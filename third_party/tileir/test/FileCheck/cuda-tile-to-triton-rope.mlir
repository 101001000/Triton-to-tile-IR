// RUN: triton-cuda-tile-opt %s --pass-pipeline="builtin.module(convert-cuda-tile-to-triton{auto-plain-loads=false},reconcile-unrealized-casts)" | FileCheck %s

// Test: RoPE kernel. Exercises general N-d reshapes (-> tt.reshape), fma
// (-> math.fma), join_tokens (erased with the token pre-pass) and
// descriptor loads/stores with 3-d/4-d block shapes.

cuda_tile.module @kernels {
  entry @_rope_kernel_Kt2_A4f16_7v8l0_8t1_p16_A4f16_7v8l0_8t1_p16_A3f16_3v8l0_4t1_p16_A3f16_3v8l0_4t1_p16_I1_I4096_I16_I16_I32(%arg0: tile<ptr<f16>>, %arg1: tile<i32>, %arg2: tile<i32>, %arg3: tile<i32>, %arg4: tile<i32>, %arg5: tile<i32>, %arg6: tile<i32>, %arg7: tile<i32>, %arg8: tile<i32>, %arg9: tile<ptr<f16>>, %arg10: tile<i32>, %arg11: tile<i32>, %arg12: tile<i32>, %arg13: tile<i32>, %arg14: tile<i32>, %arg15: tile<i32>, %arg16: tile<i32>, %arg17: tile<i32>, %arg18: tile<ptr<f16>>, %arg19: tile<i32>, %arg20: tile<i32>, %arg21: tile<i32>, %arg22: tile<i32>, %arg23: tile<i32>, %arg24: tile<i32>, %arg25: tile<ptr<f16>>, %arg26: tile<i32>, %arg27: tile<i32>, %arg28: tile<i32>, %arg29: tile<i32>, %arg30: tile<i32>, %arg31: tile<i32>) optimization_hints=<default = {occupancy = 1}> {
    %0 = make_token : token
    %assume = assume div_by<16>, %arg0 : tile<ptr<f16>>
    %assume_0 = assume div_by<8>, %arg5 : tile<i32>
    %assume_1 = assume div_by<8>, %arg6 : tile<i32>
    %assume_2 = assume div_by<8>, %arg7 : tile<i32>
    %assume_3 = assume div_by<16>, %arg9 : tile<ptr<f16>>
    %assume_4 = assume div_by<8>, %arg14 : tile<i32>
    %assume_5 = assume div_by<8>, %arg15 : tile<i32>
    %assume_6 = assume div_by<8>, %arg16 : tile<i32>
    %assume_7 = assume div_by<16>, %arg18 : tile<ptr<f16>>
    %assume_8 = assume div_by<8>, %arg22 : tile<i32>
    %assume_9 = assume div_by<8>, %arg23 : tile<i32>
    %assume_10 = assume div_by<16>, %arg25 : tile<ptr<f16>>
    %assume_11 = assume div_by<8>, %arg29 : tile<i32>
    %assume_12 = assume div_by<8>, %arg30 : tile<i32>
    %cst_1_i32 = constant <i32: 1> : tile<i32>
    %cst_1_i32_13 = constant <i32: 1> : tile<i32>
    %cst_1_i32_14 = constant <i32: 1> : tile<i32>
    %cst_1_i32_15 = constant <i32: 1> : tile<i32>
    %assume_16 = assume bounded<0, ?>, %arg1 : tile<i32>
    %assume_17 = assume bounded<0, ?>, %arg2 : tile<i32>
    %assume_18 = assume bounded<0, ?>, %arg3 : tile<i32>
    %assume_19 = assume bounded<0, ?>, %arg4 : tile<i32>
    %assume_assume = assume bounded<0, ?>, %assume_0 : tile<i32>
    %assume_assume_assume = assume div_by<8>, %assume_assume : tile<i32>
    %assume_assume_20 = assume bounded<0, ?>, %assume_1 : tile<i32>
    %assume_assume_assume_21 = assume div_by<8>, %assume_assume_20 : tile<i32>
    %assume_assume_22 = assume bounded<0, ?>, %assume_2 : tile<i32>
    %assume_assume_assume_23 = assume div_by<8>, %assume_assume_22 : tile<i32>
    %tview = make_tensor_view %assume, shape = [%assume_16, %assume_17, %assume_18, %assume_19], strides = [%assume_assume_assume, %assume_assume_assume_21, %assume_assume_assume_23, 1] : tile<i32> -> tensor_view<?x?x?x?xf16, strides=[?,?,?,1]>
    %assume_24 = assume bounded<0, ?>, %arg10 : tile<i32>
    %assume_25 = assume bounded<0, ?>, %arg11 : tile<i32>
    %assume_26 = assume bounded<0, ?>, %arg12 : tile<i32>
    %assume_27 = assume bounded<0, ?>, %arg13 : tile<i32>
    %assume_assume_28 = assume bounded<0, ?>, %assume_4 : tile<i32>
    %assume_assume_assume_29 = assume div_by<8>, %assume_assume_28 : tile<i32>
    %assume_assume_30 = assume bounded<0, ?>, %assume_5 : tile<i32>
    %assume_assume_assume_31 = assume div_by<8>, %assume_assume_30 : tile<i32>
    %assume_assume_32 = assume bounded<0, ?>, %assume_6 : tile<i32>
    %assume_assume_assume_33 = assume div_by<8>, %assume_assume_32 : tile<i32>
    %tview_34 = make_tensor_view %assume_3, shape = [%assume_24, %assume_25, %assume_26, %assume_27], strides = [%assume_assume_assume_29, %assume_assume_assume_31, %assume_assume_assume_33, 1] : tile<i32> -> tensor_view<?x?x?x?xf16, strides=[?,?,?,1]>
    %assume_35 = assume bounded<0, ?>, %arg19 : tile<i32>
    %assume_36 = assume bounded<0, ?>, %arg20 : tile<i32>
    %assume_37 = assume bounded<0, ?>, %arg21 : tile<i32>
    %assume_assume_38 = assume bounded<0, ?>, %assume_8 : tile<i32>
    %assume_assume_assume_39 = assume div_by<8>, %assume_assume_38 : tile<i32>
    %assume_assume_40 = assume bounded<0, ?>, %assume_9 : tile<i32>
    %assume_assume_assume_41 = assume div_by<8>, %assume_assume_40 : tile<i32>
    %tview_42 = make_tensor_view %assume_7, shape = [%assume_35, %assume_36, %assume_37], strides = [%assume_assume_assume_39, %assume_assume_assume_41, 1] : tile<i32> -> tensor_view<?x?x?xf16, strides=[?,?,1]>
    %assume_43 = assume bounded<0, ?>, %arg26 : tile<i32>
    %assume_44 = assume bounded<0, ?>, %arg27 : tile<i32>
    %assume_45 = assume bounded<0, ?>, %arg28 : tile<i32>
    %assume_assume_46 = assume bounded<0, ?>, %assume_11 : tile<i32>
    %assume_assume_assume_47 = assume div_by<8>, %assume_assume_46 : tile<i32>
    %assume_assume_48 = assume bounded<0, ?>, %assume_12 : tile<i32>
    %assume_assume_assume_49 = assume div_by<8>, %assume_assume_48 : tile<i32>
    %tview_50 = make_tensor_view %assume_10, shape = [%assume_43, %assume_44, %assume_45], strides = [%assume_assume_assume_47, %assume_assume_assume_49, 1] : tile<i32> -> tensor_view<?x?x?xf16, strides=[?,?,1]>
    %cst_4096_i32 = constant <i32: 4096> : tile<i32>
    %blockId_x, %blockId_y, %blockId_z = get_tile_block_id : tile<i32>
    %1 = divi %blockId_x, %cst_4096_i32 signed rounding<negative_inf> : tile<i32>
    %2 = remi %blockId_x, %cst_4096_i32 signed : tile<i32>
    %cst_0_i32 = constant <i32: 0> : tile<i32>
    %3 = cmpi less_than %2, %cst_0_i32, signed : tile<i32> -> tile<i1>
    %false = constant <i1: false> : tile<i1>
    %4 = xori %3, %false : tile<i1>
    %5 = cmpi not_equal %2, %cst_0_i32, signed : tile<i32> -> tile<i1>
    %6 = andi %4, %5 : tile<i1>
    %7 = addi %2, %cst_4096_i32 : tile<i32>
    %8 = select %6, %7, %2 : tile<i1>, tile<i32>
    %cst_0_i32_51 = constant <i32: 0> : tile<i32>
    %cst_0_i32_52 = constant <i32: 0> : tile<i32>
    %pview = make_partition_view %tview_42 : partition_view<tile=(1x1x32), padding_value = zero, tensor_view<?x?x?xf16, strides=[?,?,1]>>
    %tile, %result_token = load_view_tko weak %pview[%cst_0_i32_51, %8, %cst_0_i32_52] token = %0 : partition_view<tile=(1x1x32), padding_value = zero, tensor_view<?x?x?xf16, strides=[?,?,1]>>, tile<i32> -> tile<1x1x32xf16>, token
    %reshape = reshape %tile : tile<1x1x32xf16> -> tile<1x32xf16>
    %cst_0_i32_53 = constant <i32: 0> : tile<i32>
    %pview_54 = make_partition_view %tview_50 : partition_view<tile=(1x1x32), padding_value = zero, tensor_view<?x?x?xf16, strides=[?,?,1]>>
    %tile_55, %result_token_56 = load_view_tko weak %pview_54[%cst_0_i32_51, %8, %cst_0_i32_53] token = %0 : partition_view<tile=(1x1x32), padding_value = zero, tensor_view<?x?x?xf16, strides=[?,?,1]>>, tile<i32> -> tile<1x1x32xf16>, token
    %reshape_57 = reshape %tile_55 : tile<1x1x32xf16> -> tile<1x32xf16>
    %cst_0_i32_58 = constant <i32: 0> : tile<i32>
    %cst_0_i32_59 = constant <i32: 0> : tile<i32>
    %pview_60 = make_partition_view %tview : partition_view<tile=(1x16x1x32), padding_value = zero, tensor_view<?x?x?x?xf16, strides=[?,?,?,1]>>
    %tile_61, %result_token_62 = load_view_tko weak %pview_60[%1, %cst_0_i32_58, %8, %cst_0_i32_59] token = %0 : partition_view<tile=(1x16x1x32), padding_value = zero, tensor_view<?x?x?x?xf16, strides=[?,?,?,1]>>, tile<i32> -> tile<1x16x1x32xf16>, token
    %9 = join_tokens %0, %result_token_62 : token
    %reshape_63 = reshape %tile_61 : tile<1x16x1x32xf16> -> tile<16x32xf16>
    %cst_0_i32_64 = constant <i32: 0> : tile<i32>
    %cst_1_i32_65 = constant <i32: 1> : tile<i32>
    %pview_66 = make_partition_view %tview : partition_view<tile=(1x16x1x32), padding_value = zero, tensor_view<?x?x?x?xf16, strides=[?,?,?,1]>>
    %tile_67, %result_token_68 = load_view_tko weak %pview_66[%1, %cst_0_i32_64, %8, %cst_1_i32_65] token = %0 : partition_view<tile=(1x16x1x32), padding_value = zero, tensor_view<?x?x?x?xf16, strides=[?,?,?,1]>>, tile<i32> -> tile<1x16x1x32xf16>, token
    %10 = join_tokens %9, %result_token_68 : token
    %reshape_69 = reshape %tile_67 : tile<1x16x1x32xf16> -> tile<16x32xf16>
    %bcast = broadcast %reshape : tile<1x32xf16> -> tile<16x32xf16>
    %bcast_70 = broadcast %reshape_57 : tile<1x32xf16> -> tile<16x32xf16>
    %11 = mulf %reshape_69, %bcast_70  : tile<16x32xf16>
    %12 = negf %11 : tile<16x32xf16>
    %13 = fma %reshape_63, %bcast, %12  : tile<16x32xf16>
    %bcast_71 = broadcast %reshape : tile<1x32xf16> -> tile<16x32xf16>
    %bcast_72 = broadcast %reshape_57 : tile<1x32xf16> -> tile<16x32xf16>
    %14 = mulf %reshape_63, %bcast_72  : tile<16x32xf16>
    %15 = fma %reshape_69, %bcast_71, %14  : tile<16x32xf16>
    %cst_0_i32_73 = constant <i32: 0> : tile<i32>
    %cst_0_i32_74 = constant <i32: 0> : tile<i32>
    %reshape_75 = reshape %13 : tile<16x32xf16> -> tile<1x16x1x32xf16>
    %pview_76 = make_partition_view %tview : partition_view<tile=(1x16x1x32), tensor_view<?x?x?x?xf16, strides=[?,?,?,1]>>
    %16 = store_view_tko weak %reshape_75, %pview_76[%1, %cst_0_i32_73, %8, %cst_0_i32_74] token = %10 : tile<1x16x1x32xf16>, partition_view<tile=(1x16x1x32), tensor_view<?x?x?x?xf16, strides=[?,?,?,1]>>, tile<i32> -> token
    %cst_0_i32_77 = constant <i32: 0> : tile<i32>
    %cst_1_i32_78 = constant <i32: 1> : tile<i32>
    %reshape_79 = reshape %15 : tile<16x32xf16> -> tile<1x16x1x32xf16>
    %pview_80 = make_partition_view %tview : partition_view<tile=(1x16x1x32), tensor_view<?x?x?x?xf16, strides=[?,?,?,1]>>
    %17 = store_view_tko weak %reshape_79, %pview_80[%1, %cst_0_i32_77, %8, %cst_1_i32_78] token = %16 : tile<1x16x1x32xf16>, partition_view<tile=(1x16x1x32), tensor_view<?x?x?x?xf16, strides=[?,?,?,1]>>, tile<i32> -> token
    %cst_0_i32_81 = constant <i32: 0> : tile<i32>
    %cst_0_i32_82 = constant <i32: 0> : tile<i32>
    %pview_83 = make_partition_view %tview_34 : partition_view<tile=(1x16x1x32), padding_value = zero, tensor_view<?x?x?x?xf16, strides=[?,?,?,1]>>
    %tile_84, %result_token_85 = load_view_tko weak %pview_83[%1, %cst_0_i32_81, %8, %cst_0_i32_82] token = %0 : partition_view<tile=(1x16x1x32), padding_value = zero, tensor_view<?x?x?x?xf16, strides=[?,?,?,1]>>, tile<i32> -> tile<1x16x1x32xf16>, token
    %18 = join_tokens %0, %result_token_85 : token
    %reshape_86 = reshape %tile_84 : tile<1x16x1x32xf16> -> tile<16x32xf16>
    %cst_0_i32_87 = constant <i32: 0> : tile<i32>
    %cst_1_i32_88 = constant <i32: 1> : tile<i32>
    %pview_89 = make_partition_view %tview_34 : partition_view<tile=(1x16x1x32), padding_value = zero, tensor_view<?x?x?x?xf16, strides=[?,?,?,1]>>
    %tile_90, %result_token_91 = load_view_tko weak %pview_89[%1, %cst_0_i32_87, %8, %cst_1_i32_88] token = %0 : partition_view<tile=(1x16x1x32), padding_value = zero, tensor_view<?x?x?x?xf16, strides=[?,?,?,1]>>, tile<i32> -> tile<1x16x1x32xf16>, token
    %19 = join_tokens %18, %result_token_91 : token
    %reshape_92 = reshape %tile_90 : tile<1x16x1x32xf16> -> tile<16x32xf16>
    %bcast_93 = broadcast %reshape : tile<1x32xf16> -> tile<16x32xf16>
    %bcast_94 = broadcast %reshape_57 : tile<1x32xf16> -> tile<16x32xf16>
    %20 = mulf %reshape_92, %bcast_94  : tile<16x32xf16>
    %21 = negf %20 : tile<16x32xf16>
    %22 = fma %reshape_86, %bcast_93, %21  : tile<16x32xf16>
    %bcast_95 = broadcast %reshape : tile<1x32xf16> -> tile<16x32xf16>
    %bcast_96 = broadcast %reshape_57 : tile<1x32xf16> -> tile<16x32xf16>
    %23 = mulf %reshape_86, %bcast_96  : tile<16x32xf16>
    %24 = fma %reshape_92, %bcast_95, %23  : tile<16x32xf16>
    %cst_0_i32_97 = constant <i32: 0> : tile<i32>
    %cst_0_i32_98 = constant <i32: 0> : tile<i32>
    %reshape_99 = reshape %22 : tile<16x32xf16> -> tile<1x16x1x32xf16>
    %pview_100 = make_partition_view %tview_34 : partition_view<tile=(1x16x1x32), tensor_view<?x?x?x?xf16, strides=[?,?,?,1]>>
    %25 = store_view_tko weak %reshape_99, %pview_100[%1, %cst_0_i32_97, %8, %cst_0_i32_98] token = %19 : tile<1x16x1x32xf16>, partition_view<tile=(1x16x1x32), tensor_view<?x?x?x?xf16, strides=[?,?,?,1]>>, tile<i32> -> token
    %cst_0_i32_101 = constant <i32: 0> : tile<i32>
    %cst_1_i32_102 = constant <i32: 1> : tile<i32>
    %reshape_103 = reshape %24 : tile<16x32xf16> -> tile<1x16x1x32xf16>
    %pview_104 = make_partition_view %tview_34 : partition_view<tile=(1x16x1x32), tensor_view<?x?x?x?xf16, strides=[?,?,?,1]>>
    %26 = store_view_tko weak %reshape_103, %pview_104[%1, %cst_0_i32_101, %8, %cst_1_i32_102] token = %25 : tile<1x16x1x32xf16>, partition_view<tile=(1x16x1x32), tensor_view<?x?x?x?xf16, strides=[?,?,?,1]>>, tile<i32> -> token
    return
  }
}

// cos/sin loads (1x1x32 blocks) reshaped to 1x32.
// CHECK-LABEL: tt.func public @_rope_kernel_Kt2_A4f16_7v8l0_8t1_p16_A4f16_7v8l0_8t1_p16_A3f16_3v8l0_4t1_p16_A3f16_3v8l0_4t1_p16_I1_I4096_I16_I16_I32
// CHECK-SAME: (%arg0: !tt.ptr<f16>
// Descriptors: one per tensor view (deduped across partition views):
// q (4-d, block 1x16x1x32, base arg0), k (4-d, base arg9),
// cos (3-d, 1x1x32, base arg18), sin (3-d, 1x1x32, base arg25).
// CHECK: %[[DESCQ:.*]] = tt.make_tensor_descriptor %arg0, [%arg1, %arg2, %arg3, %arg4], [%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}] : <f16>, <1x16x1x32xf16>
// CHECK: %[[DESCK:.*]] = tt.make_tensor_descriptor %arg9, [%arg10, %arg11, %arg12, %arg13], [%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}] : <f16>, <1x16x1x32xf16>
// CHECK: %[[DESCCOS:.*]] = tt.make_tensor_descriptor %arg18, [%arg19, %arg20, %arg21], [%{{.*}}, %{{.*}}, %{{.*}}] : <f16>, <1x1x32xf16>
// CHECK: %[[DESCSIN:.*]] = tt.make_tensor_descriptor %arg25, [%arg26, %arg27, %arg28], [%{{.*}}, %{{.*}}, %{{.*}}] : <f16>, <1x1x32xf16>
// cos/sin descriptor loads + reshape 1x1x32 -> 1x32
// CHECK: %[[COS:.*]] = tt.descriptor_load %[[DESCCOS]][%{{.*}}, %{{.*}}, %{{.*}}] : !tt.tensordesc<1x1x32xf16> -> tensor<1x1x32xf16>
// CHECK: %[[COSR:.*]] = tt.reshape %[[COS]] : tensor<1x1x32xf16> -> tensor<1x32xf16>
// CHECK: %[[SIN:.*]] = tt.descriptor_load %[[DESCSIN]][%{{.*}}, %{{.*}}, %{{.*}}] : !tt.tensordesc<1x1x32xf16> -> tensor<1x1x32xf16>
// CHECK: %[[SINR:.*]] = tt.reshape %[[SIN]] : tensor<1x1x32xf16> -> tensor<1x32xf16>
// q/k descriptor loads + reshape 1x16x1x32 -> 16x32
// CHECK: %[[Q0:.*]] = tt.descriptor_load %[[DESCQ]][%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}] : !tt.tensordesc<1x16x1x32xf16> -> tensor<1x16x1x32xf16>
// CHECK: %[[Q0R:.*]] = tt.reshape %[[Q0]] : tensor<1x16x1x32xf16> -> tensor<16x32xf16>
// CHECK: %[[Q1:.*]] = tt.descriptor_load %[[DESCQ]][%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}] : !tt.tensordesc<1x16x1x32xf16> -> tensor<1x16x1x32xf16>
// CHECK: %[[Q1R:.*]] = tt.reshape %[[Q1]] : tensor<1x16x1x32xf16> -> tensor<16x32xf16>
// Broadcasts of cos/sin + the rotate-half pair with the negf subf idiom and fma.
// CHECK: tt.broadcast %[[COSR]] : tensor<1x32xf16> -> tensor<16x32xf16>
// CHECK: arith.subf {{.*}}, {{.*}} : tensor<16x32xf16>
// CHECK: math.fma {{.*}} : tensor<16x32xf16>
// CHECK: math.fma {{.*}} : tensor<16x32xf16>
// Stores expand back 16x32 -> 1x16x1x32 (unit dims inserted -> expand_dims).
// CHECK: %[[S0:.*]] = tt.expand_dims {{.*}} {axis = 0 : i32} : tensor<16x32xf16> -> tensor<1x16x32xf16>
// CHECK: %[[S0B:.*]] = tt.expand_dims %[[S0]] {axis = 2 : i32} : tensor<1x16x32xf16> -> tensor<1x16x1x32xf16>
// CHECK: tt.descriptor_store %[[DESCQ]][%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}], %[[S0B]] : !tt.tensordesc<1x16x1x32xf16>, tensor<1x16x1x32xf16>
// CHECK: %[[S1A:.*]] = tt.expand_dims {{.*}} {axis = 0 : i32} : tensor<16x32xf16> -> tensor<1x16x32xf16>
// CHECK: %[[S1:.*]] = tt.expand_dims %[[S1A]] {axis = 2 : i32} : tensor<1x16x32xf16> -> tensor<1x16x1x32xf16>
// CHECK: tt.descriptor_store %[[DESCQ]][%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}], %[[S1]] : !tt.tensordesc<1x16x1x32xf16>, tensor<1x16x1x32xf16>
// CHECK: %[[S2A:.*]] = tt.expand_dims {{.*}} {axis = 0 : i32} : tensor<16x32xf16> -> tensor<1x16x32xf16>
// CHECK: %[[S2:.*]] = tt.expand_dims %[[S2A]] {axis = 2 : i32} : tensor<1x16x32xf16> -> tensor<1x16x1x32xf16>
// CHECK: tt.descriptor_store %[[DESCK]][%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}], %[[S2]] : !tt.tensordesc<1x16x1x32xf16>, tensor<1x16x1x32xf16>
// CHECK: %[[S3A:.*]] = tt.expand_dims {{.*}} {axis = 0 : i32} : tensor<16x32xf16> -> tensor<1x16x32xf16>
// CHECK: %[[S3:.*]] = tt.expand_dims %[[S3A]] {axis = 2 : i32} : tensor<1x16x32xf16> -> tensor<1x16x1x32xf16>
// CHECK: tt.descriptor_store %[[DESCK]][%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}], %[[S3]] : !tt.tensordesc<1x16x1x32xf16>, tensor<1x16x1x32xf16>
// CHECK: tt.return
// CHECK-NOT: cuda_tile
// CHECK-NOT: join_tokens
// CHECK-NOT: make_token
