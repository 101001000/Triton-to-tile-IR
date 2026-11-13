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

// -----

// A reshape that only inserts unit dims must become expand_dims (chained),
// NOT tt.reshape: layout-optimization passes fold reshape results into
// consumers by dropping the op, which leaves downstream stores with
// mismatched value/ptr types.
// CHECK-LABEL: tt.func public @unit_insert_reshape
module {
  cuda_tile.module @cuda_tile_module {
    entry @unit_insert_reshape(%arg0: tile<ptr<f32>>, %arg1: tile<ptr<f32>>) {
      %assume_a = assume div_by<16>, %arg0 : tile<ptr<f32>>
      %assume_o = assume div_by<16>, %arg1 : tile<ptr<f32>>
      // Load side: scalar ptr -> 128x8 via materialize + broadcast + offset.
      %ra = reshape %assume_a : tile<ptr<f32>> -> tile<1x1xptr<f32>>
      %ba = broadcast %ra : tile<1x1xptr<f32>> -> tile<128x8xptr<f32>>
      %i0 = iota : tile<128xi32>
      %i0r = reshape %i0 : tile<128xi32> -> tile<128x1xi32>
      %i0b = broadcast %i0r : tile<128x1xi32> -> tile<128x8xi32>
      %pa = offset %ba, %i0b : tile<128x8xptr<f32>>, tile<128x8xi32> -> tile<128x8xptr<f32>>
      %va, %ta = load_ptr_tko weak %pa : tile<128x8xptr<f32>> -> tile<128x8xf32>, token
      // 128x8 -> 1x1x128x8: unit dims inserted at the front -> expand_dims.
      %v128 = reshape %va : tile<128x8xf32> -> tile<1x1x128x8xf32>
      // Store side: index math in 1x1x128x8 like the recurrent kernel.
      %ro = reshape %assume_o : tile<ptr<f32>> -> tile<1x1x1x1xptr<f32>>
      %bo = broadcast %ro : tile<1x1x1x1xptr<f32>> -> tile<1x1x128x8xptr<f32>>
      %i1 = iota : tile<8xi32>
      %r1 = reshape %i1 : tile<8xi32> -> tile<1x1x1x8xi32>
      %b1 = broadcast %r1 : tile<1x1x1x8xi32> -> tile<1x1x128x8xi32>
      %po = offset %bo, %b1 : tile<1x1x128x8xptr<f32>>, tile<1x1x128x8xi32> -> tile<1x1x128x8xptr<f32>>
      %to = store_ptr_tko weak %po, %v128 : tile<1x1x128x8xptr<f32>>, tile<1x1x128x8xf32> -> token
      return
    }
  }
}

// CHECK: %[[V8:.*]] = tt.load
// CHECK: %[[E1:.*]] = tt.expand_dims %[[V8]] {axis = 0 : i32} : tensor<128x8xf32> -> tensor<1x128x8xf32>
// CHECK: %[[E2:.*]] = tt.expand_dims %[[E1]] {axis = 1 : i32} : tensor<1x128x8xf32> -> tensor<1x1x128x8xf32>
// CHECK: tt.store %{{.*}}, %[[E2]]

// -----

// CHECK-LABEL: tt.func public @tanh_tile
module {
  cuda_tile.module @cuda_tile_module {
    entry @tanh_tile(%arg0: tile<ptr<f32>>, %arg1: tile<ptr<f32>>) {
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
      %t = tanh %va : tile<64xf32>
      %to = store_ptr_tko weak %po, %t : tile<64xptr<f32>>, tile<64xf32> -> token
      return
    }
  }
}

// CHECK: %[[VT:.*]] = tt.load
// CHECK: math.tanh %[[VT]] : tensor<64xf32>
// CHECK: tt.store

// -----

// CHECK-LABEL: tt.func public @log_tile
module {
  cuda_tile.module @cuda_tile_module {
    entry @log_tile(%arg0: tile<ptr<f32>>, %arg1: tile<ptr<f32>>) {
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
      %l = log %va : tile<64xf32>
      %to = store_ptr_tko weak %po, %l : tile<64xptr<f32>>, tile<64xf32> -> token
      return
    }
  }
}

// CHECK: %[[VL:.*]] = tt.load
// CHECK: math.log %[[VL]] : tensor<64xf32>
// CHECK: tt.store

// -----

// extract lowers to tt.gather: out[m, 0] = src[m, idx] along the sliced dim.
// CHECK-LABEL: tt.func public @extract_col
module {
  cuda_tile.module @cuda_tile_module {
    entry @extract_col(%arg0: tile<ptr<f32>>, %arg1: tile<ptr<f32>>) {
      %assume_a = assume div_by<16>, %arg0 : tile<ptr<f32>>
      %assume_o = assume div_by<16>, %arg1 : tile<ptr<f32>>
      %c0 = constant <i32: 0> : tile<i32>
      %c1 = constant <i32: 1> : tile<i32>
      %wt = constant <f32: 0.0> : tile<8x8xf32>
      %e = extract %wt[%c0, %c1] : tile<8x8xf32> -> tile<8x1xf32>
      %ra = reshape %assume_a : tile<ptr<f32>> -> tile<1x1xptr<f32>>
      %ba = broadcast %ra : tile<1x1xptr<f32>> -> tile<8x1xptr<f32>>
      %i0 = iota : tile<8xi32>
      %i0r = reshape %i0 : tile<8xi32> -> tile<8x1xi32>
      %pa = offset %ba, %i0r : tile<8x1xptr<f32>>, tile<8x1xi32> -> tile<8x1xptr<f32>>
      %va, %ta = load_ptr_tko weak %pa : tile<8x1xptr<f32>> -> tile<8x1xf32>, token
      %ro = reshape %assume_o : tile<ptr<f32>> -> tile<1x1xptr<f32>>
      %bo = broadcast %ro : tile<1x1xptr<f32>> -> tile<8x1xptr<f32>>
      %po = offset %bo, %i0r : tile<8x1xptr<f32>>, tile<8x1xi32> -> tile<8x1xptr<f32>>
      %to = store_ptr_tko weak %po, %e : tile<8x1xptr<f32>>, tile<8x1xf32> -> token
      return
    }
  }
}

// CHECK: %[[SRC:.*]] = arith.constant dense<0.000000e+00> : tensor<8x8xf32>
// CHECK: %[[IDX:.*]] = tt.splat
// CHECK: %[[IDXV:.*]] = tt.broadcast %{{.*}} : tensor<1x1xi32> -> tensor<8x1xi32>
// CHECK: tt.gather %[[SRC]][%[[IDXV]]] {axis = 1 : i32} : (tensor<8x8xf32>, tensor<8x1xi32>) -> tensor<8x1xf32>
// CHECK: tt.store

// -----

// CHECK-LABEL: tt.func public @ori_tile
module {
  cuda_tile.module @cuda_tile_module {
    entry @ori_tile(%arg0: tile<ptr<i32>>, %arg1: tile<ptr<i32>>) {
      %assume_a = assume div_by<16>, %arg0 : tile<ptr<i32>>
      %assume_o = assume div_by<16>, %arg1 : tile<ptr<i32>>
      %iota = iota : tile<64xi32>
      %ra = reshape %assume_a : tile<ptr<i32>> -> tile<1xptr<i32>>
      %ba = broadcast %ra : tile<1xptr<i32>> -> tile<64xptr<i32>>
      %ro = reshape %assume_o : tile<ptr<i32>> -> tile<1xptr<i32>>
      %bo = broadcast %ro : tile<1xptr<i32>> -> tile<64xptr<i32>>
      %pa = offset %ba, %iota : tile<64xptr<i32>>, tile<64xi32> -> tile<64xptr<i32>>
      %po = offset %bo, %iota : tile<64xptr<i32>>, tile<64xi32> -> tile<64xptr<i32>>
      %va, %ta = load_ptr_tko weak %pa : tile<64xptr<i32>> -> tile<64xi32>, token
      %vb, %tb = load_ptr_tko weak %po : tile<64xptr<i32>> -> tile<64xi32>, token
      %o = ori %va, %vb : tile<64xi32>
      %to = store_ptr_tko weak %po, %o : tile<64xptr<i32>>, tile<64xi32> -> token
      return
    }
  }
}

// CHECK: %[[A:.*]] = tt.load
// CHECK: %[[B:.*]] = tt.load
// CHECK: arith.ori %[[A]], %[[B]] : tensor<64xi32>
// CHECK: tt.store

// -----

// CHECK-LABEL: tt.func public @shift_tile
module {
  cuda_tile.module @cuda_tile_module {
    entry @shift_tile(%arg0: tile<ptr<i32>>, %arg1: tile<ptr<i32>>) {
      %assume_a = assume div_by<16>, %arg0 : tile<ptr<i32>>
      %assume_o = assume div_by<16>, %arg1 : tile<ptr<i32>>
      %iota = iota : tile<64xi32>
      %ra = reshape %assume_a : tile<ptr<i32>> -> tile<1xptr<i32>>
      %ba = broadcast %ra : tile<1xptr<i32>> -> tile<64xptr<i32>>
      %ro = reshape %assume_o : tile<ptr<i32>> -> tile<1xptr<i32>>
      %bo = broadcast %ro : tile<1xptr<i32>> -> tile<64xptr<i32>>
      %pa = offset %ba, %iota : tile<64xptr<i32>>, tile<64xi32> -> tile<64xptr<i32>>
      %po = offset %bo, %iota : tile<64xptr<i32>>, tile<64xi32> -> tile<64xptr<i32>>
      %va, %ta = load_ptr_tko weak %pa : tile<64xptr<i32>> -> tile<64xi32>, token
      %c4 = constant <i32: 4> : tile<64xi32>
      %sr = shri %va, %c4 signed : tile<64xi32>
      %sl = shli %sr, %c4 : tile<64xi32>
      %to = store_ptr_tko weak %po, %sl : tile<64xptr<i32>>, tile<64xi32> -> token
      return
    }
  }
}

// CHECK: %[[A:.*]] = tt.load
// CHECK: arith.shrsi %[[A]], {{.*}} : tensor<64xi32>
// CHECK: arith.shli {{.*}}, {{.*}} : tensor<64xi32>
// CHECK: tt.store
