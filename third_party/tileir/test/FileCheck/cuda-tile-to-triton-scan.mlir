// RUN: triton-cuda-tile-opt %s --pass-pipeline="builtin.module(convert-cuda-tile-to-triton,reconcile-unrealized-casts)" -split-input-file | FileCheck %s

// Reverse translation of a cumulative-sum kernel (CUDA Tile IR -> Triton IR),
// modeled on the `_chunk_cumsum_kernel` of the gated-delta-rule group. The
// input is the (assume-stripped) shape `convert-triton-to-cuda-tile` emits.

// CHECK-LABEL: tt.func public @cumsum
module {
  cuda_tile.module @cuda_tile_module {
    entry @cumsum(%arg0: tile<ptr<f32>>, %arg1: tile<ptr<f32>>) {
      %assume_a = assume div_by<16>, %arg0 : tile<ptr<f32>>
      %assume_o = assume div_by<16>, %arg1 : tile<ptr<f32>>
      %iota = iota : tile<64xi32>
      %ra = reshape %assume_a : tile<ptr<f32>> -> tile<1xptr<f32>>
      %ba = broadcast %ra : tile<1xptr<f32>> -> tile<64xptr<f32>>
      %ro = reshape %assume_o : tile<ptr<f32>> -> tile<1xptr<f32>>
      %bo = broadcast %ro : tile<1xptr<f32>> -> tile<64xptr<f32>>
      %pa = offset %ba, %iota : tile<64xptr<f32>>, tile<64xi32> -> tile<64xptr<f32>>
      %po = offset %bo, %iota : tile<64xptr<f32>>, tile<64xi32> -> tile<64xptr<f32>>
      %va, %ta = load_ptr_tko weak %pa : tile<64xptr<f32>> -> tile<64xf32>, token
      // cumsum over the tile, combiner args are element scalars
      %scan = scan %va dim=0 reverse=false identities=[0.000000e+00 : f32] : tile<64xf32> -> tile<64xf32>
      (%lhs: tile<f32>, %rhs: tile<f32>) {
        %add = addf %lhs, %rhs  : tile<f32>
        yield %add : tile<f32>
      }
      %to = store_ptr_tko weak %po, %scan : tile<64xptr<f32>>, tile<64xf32> -> token
      return
    }
  }
}

// CHECK: %[[V:.*]] = tt.load
// CHECK: %[[S:.*]] = "tt.scan"(%[[V]]) <{axis = 0 : i32, reverse = false}> ({
// CHECK-NEXT: ^bb0(%[[A0:.*]]: f32, %[[A1:.*]]: f32):
// CHECK-NEXT: %[[ADD:.*]] = arith.addf %[[A0]], %[[A1]] : f32
// CHECK-NEXT: tt.scan.return %[[ADD]] : f32
// CHECK-NEXT: }) : (tensor<64xf32>) -> tensor<64xf32>
// CHECK: tt.store

// -----

// A reverse scan (`reverse=true`) must keep the flag.
// CHECK-LABEL: tt.func public @cumsum_rev
module {
  cuda_tile.module @cuda_tile_module {
    entry @cumsum_rev(%arg0: tile<ptr<f32>>, %arg1: tile<ptr<f32>>) {
      %assume_a = assume div_by<16>, %arg0 : tile<ptr<f32>>
      %assume_o = assume div_by<16>, %arg1 : tile<ptr<f32>>
      %iota = iota : tile<64xi32>
      %ra = reshape %assume_a : tile<ptr<f32>> -> tile<1xptr<f32>>
      %ba = broadcast %ra : tile<1xptr<f32>> -> tile<64xptr<f32>>
      %ro = reshape %assume_o : tile<ptr<f32>> -> tile<1xptr<f32>>
      %bo = broadcast %ro : tile<1xptr<f32>> -> tile<64xptr<f32>>
      %pa = offset %ba, %iota : tile<64xptr<f32>>, tile<64xi32> -> tile<64xptr<f32>>
      %po = offset %bo, %iota : tile<64xptr<f32>>, tile<64xi32> -> tile<64xptr<f32>>
      %va, %ta = load_ptr_tko weak %pa : tile<64xptr<f32>> -> tile<64xf32>, token
      %scan = scan %va dim=0 reverse=true identities=[0.000000e+00 : f32] : tile<64xf32> -> tile<64xf32>
      (%lhs: tile<f32>, %rhs: tile<f32>) {
        %add = addf %lhs, %rhs  : tile<f32>
        yield %add : tile<f32>
      }
      %to = store_ptr_tko weak %po, %scan : tile<64xptr<f32>>, tile<64xf32> -> token
      return
    }
  }
}

// CHECK: %[[VR:.*]] = tt.load
// CHECK: "tt.scan"(%[[VR]]) <{axis = 0 : i32, reverse = true}>

// -----

// CHECK-LABEL: tt.func public @abs_tile
module {
  cuda_tile.module @cuda_tile_module {
    entry @abs_tile(%arg0: tile<ptr<f32>>, %arg1: tile<ptr<f32>>) {
      %assume_a = assume div_by<16>, %arg0 : tile<ptr<f32>>
      %assume_o = assume div_by<16>, %arg1 : tile<ptr<f32>>
      %iota = iota : tile<64xi32>
      %ra = reshape %assume_a : tile<ptr<f32>> -> tile<1xptr<f32>>
      %ba = broadcast %ra : tile<1xptr<f32>> -> tile<64xptr<f32>>
      %ro = reshape %assume_o : tile<ptr<f32>> -> tile<1xptr<f32>>
      %bo = broadcast %ro : tile<1xptr<f32>> -> tile<64xptr<f32>>
      %pa = offset %ba, %iota : tile<64xptr<f32>>, tile<64xi32> -> tile<64xptr<f32>>
      %po = offset %bo, %iota : tile<64xptr<f32>>, tile<64xi32> -> tile<64xptr<f32>>
      %va, %ta = load_ptr_tko weak %pa : tile<64xptr<f32>> -> tile<64xf32>, token
      %abs = absf %va : tile<64xf32>
      %to = store_ptr_tko weak %po, %abs : tile<64xptr<f32>>, tile<64xf32> -> token
      return
    }
  }
}

// CHECK: %[[VA:.*]] = tt.load
// CHECK: math.absf %[[VA]] : tensor<64xf32>
// CHECK: tt.store

// -----

// CHECK-LABEL: tt.func public @cmpf_tile
module {
  cuda_tile.module @cuda_tile_module {
    entry @cmpf_tile(%arg0: tile<ptr<f32>>, %arg1: tile<ptr<f32>>, %arg2: tile<ptr<f32>>) {
      %assume_a = assume div_by<16>, %arg0 : tile<ptr<f32>>
      %assume_b = assume div_by<16>, %arg1 : tile<ptr<f32>>
      %assume_o = assume div_by<16>, %arg2 : tile<ptr<f32>>
      %iota = iota : tile<64xi32>
      %ra = reshape %assume_a : tile<ptr<f32>> -> tile<1xptr<f32>>
      %ba = broadcast %ra : tile<1xptr<f32>> -> tile<64xptr<f32>>
      %rb = reshape %assume_b : tile<ptr<f32>> -> tile<1xptr<f32>>
      %bb = broadcast %rb : tile<1xptr<f32>> -> tile<64xptr<f32>>
      %ro = reshape %assume_o : tile<ptr<f32>> -> tile<1xptr<f32>>
      %bo = broadcast %ro : tile<1xptr<f32>> -> tile<64xptr<f32>>
      %pa = offset %ba, %iota : tile<64xptr<f32>>, tile<64xi32> -> tile<64xptr<f32>>
      %pb = offset %bb, %iota : tile<64xptr<f32>>, tile<64xi32> -> tile<64xptr<f32>>
      %po = offset %bo, %iota : tile<64xptr<f32>>, tile<64xi32> -> tile<64xptr<f32>>
      %va, %ta = load_ptr_tko weak %pa : tile<64xptr<f32>> -> tile<64xf32>, token
      %vb, %tb = load_ptr_tko weak %pb : tile<64xptr<f32>> -> tile<64xf32>, token
      %c = cmpf less_than ordered %va, %vb : tile<64xf32> -> tile<64xi1>
      %s = select %c, %va, %vb : tile<64xi1>, tile<64xf32>
      %to = store_ptr_tko weak %po, %s : tile<64xptr<f32>>, tile<64xf32> -> token
      return
    }
  }
}

// CHECK: %[[CA:.*]] = tt.load
// CHECK: %[[CB:.*]] = tt.load
// CHECK: arith.cmpf olt, %[[CA]], %[[CB]] : tensor<64xf32>
// CHECK: arith.select
// CHECK: tt.store
