// RUN: triton-cuda-tile-opt %s --pass-pipeline="builtin.module(convert-cuda-tile-to-triton,reconcile-unrealized-casts)" -split-input-file | FileCheck %s

// Descriptor-table reads (group-gemm style: a ?x5xi64 table of
// [ptr, shape..., strides...] rows, tile 1x8) must not lower to TMA:
// the tile exceeds the static row width (8 > 5) and the row pitch
// (5 * 8B = 40B) is not a 16-byte multiple, so the tensormap is invalid
// and faults with a misaligned address at runtime.

// CHECK-LABEL: tt.func public @table_read
module {
  cuda_tile.module @cuda_tile_module {
    entry @table_read(%arg0: tile<ptr<i64>>, %arg1: tile<i32>) {
      %tok = make_token : token
      %tview = make_tensor_view %arg0, shape = [%arg1, 5], strides = [5, 1] : tile<i32> -> tensor_view<?x5xi64, strides=[5,1]>
      %pview = make_partition_view %tview : partition_view<tile=(1x8), tensor_view<?x5xi64, strides=[5,1]>>
      %c0 = constant <i32: 0> : tile<i32>
      %for = for %i in (%c0 to %arg1, step %c0) : tile<i32> iter_values(%acc = %c0) -> (tile<i32>) {
        %tile, %t = load_view_tko weak %pview[%i, %c0] token = %tok : partition_view<tile=(1x8), tensor_view<?x5xi64, strides=[5,1]>>, tile<i32> -> tile<1x8xi64>, token
        %e = extract %tile[%c0, %c0] : tile<1x8xi64> -> tile<1x1xi64>
        %s = reshape %e : tile<1x1xi64> -> tile<i64>
        %t32 = trunci %s : tile<i64> -> tile<i32>
        %sum = addi %acc, %t32 : tile<i32>
        continue %sum : tile<i32>
      }
      return
    }
  }
}

// Plain pointer path: no descriptor ops anywhere.
// CHECK-NOT: tt.make_tensor_descriptor
// CHECK-NOT: tt.descriptor_load

// -----

// Normal f16 tiles keep their TMA lowering (no regression).
// CHECK-LABEL: tt.func public @tma_kept
module {
  cuda_tile.module @cuda_tile_module {
    entry @tma_kept(%arg0: tile<ptr<f16>>, %arg1: tile<i32>, %arg2: tile<i32>) {
      %tok = make_token : token
      %assume = assume div_by<16>, %arg0 : tile<ptr<f16>>
      %tview = make_tensor_view %assume, shape = [%arg1, %arg2], strides = [%arg2, 1] : tile<i32> -> tensor_view<?x?xf16, strides=[?,1]>
      %pview = make_partition_view %tview : partition_view<tile=(64x128), padding_value = zero, tensor_view<?x?xf16, strides=[?,1]>>
      %c0 = constant <i32: 0> : tile<i32>
      %c1 = constant <i32: 1> : tile<i32>
      %c0f = constant <f32: 0.000000e+00> : tile<f32>
      %for = for %i in (%c0 to %arg1, step %c1) : tile<i32> iter_values(%acc = %c0f) -> (tile<f32>) {        %tile, %t = load_view_tko weak %pview[%i, %c0] token = %tok : partition_view<tile=(64x128), padding_value = zero, tensor_view<?x?xf16, strides=[?,1]>>, tile<i32> -> tile<64x128xf16>, token
        %e = extract %tile[%c0, %c0] : tile<64x128xf16> -> tile<1x1xf16>
        %s = reshape %e : tile<1x1xf16> -> tile<f16>
        %ef = ftof %s : tile<f16> -> tile<f32>
        %sum = addf %ef, %acc : tile<f32>
        continue %sum : tile<f32>
      }
      return
    }
  }
}

// CHECK: tt.make_tensor_descriptor
// CHECK: tt.descriptor_load
