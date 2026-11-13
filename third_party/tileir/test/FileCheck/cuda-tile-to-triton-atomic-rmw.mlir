// RUN: triton-cuda-tile-opt %s --pass-pipeline="builtin.module(convert-cuda-tile-to-triton,reconcile-unrealized-casts)" -split-input-file | FileCheck %s

// Reverse translation of an atomic accumulation (CUDA Tile IR -> Triton IR),
// modeled on the `%result_175` atomic of the `_moe_actgrad_bwd_kernel`. The
// `token` input of `atomic_rmw_tko` must be dropped and the op lowered to
// `tt.atomic_rmw` (old value result, relaxed/device -> relaxed/gpu).

// CHECK-LABEL: tt.func public @atomic_add
module {
  cuda_tile.module @cuda_tile_module {
    entry @atomic_add(%arg0: tile<ptr<f32>>, %arg1: tile<ptr<f32>>) {
      %assume_a = assume div_by<16>, %arg0 : tile<ptr<f32>>
      %assume_o = assume div_by<16>, %arg1 : tile<ptr<f32>>
      %tok = make_token : token
      %iota = iota : tile<64xi32>
      %ra = reshape %assume_a : tile<ptr<f32>> -> tile<1xptr<f32>>
      %ba = broadcast %ra : tile<1xptr<f32>> -> tile<64xptr<f32>>
      %ro = reshape %assume_o : tile<ptr<f32>> -> tile<1xptr<f32>>
      %bo = broadcast %ro : tile<1xptr<f32>> -> tile<64xptr<f32>>
      %pa = offset %ba, %iota : tile<64xptr<f32>>, tile<64xi32> -> tile<64xptr<f32>>
      %vo, %to = load_ptr_tko weak %pa token=%tok : tile<64xptr<f32>> -> tile<64xf32>, token
      // acc[64] += val[64], atomically; mask keeps lane 0 out
      %c0 = constant <i32: 0> : tile<64xi32>
      %c1 = constant <i32: 1> : tile<64xi32>
      %mask = cmpi greater_than %iota, %c0, signed : tile<64xi32> -> tile<64xi1>
      %res, %tres = atomic_rmw_tko relaxed device %bo, addf, %vo, %mask token=%tok : tile<64xptr<f32>>, tile<64xf32>, tile<64xi1> -> tile<64xf32>, token
      return
    }
  }
}

// CHECK: %[[VAL:.*]] = tt.load %{{.*}} : tensor<64x!tt.ptr<f32>>
// CHECK: %[[OLD:.*]] = tt.atomic_rmw fadd, relaxed, gpu, %{{.*}}, %[[VAL:.*]], %{{.*}} : (tensor<64x!tt.ptr<f32>>, tensor<64xf32>, tensor<64xi1>) -> tensor<64xf32>

// -----

// Unmasked XCHG (exchange): no mask operand on tt.atomic_rmw.
// CHECK-LABEL: tt.func public @atomic_xchg
module {
  cuda_tile.module @cuda_tile_module {
    entry @atomic_xchg(%arg0: tile<ptr<i32>>) {
      %assume_a = assume div_by<16>, %arg0 : tile<ptr<i32>>
      %tok = make_token : token
      %iota = iota : tile<64xi32>
      %ra = reshape %assume_a : tile<ptr<i32>> -> tile<1xptr<i32>>
      %ba = broadcast %ra : tile<1xptr<i32>> -> tile<64xptr<i32>>
      %pa = offset %ba, %iota : tile<64xptr<i32>>, tile<64xi32> -> tile<64xptr<i32>>
      %c1 = constant <i32: 1> : tile<64xi32>
      %res, %tres = atomic_rmw_tko acquire sys %pa, xchg, %c1 token=%tok : tile<64xptr<i32>>, tile<64xi32> -> tile<64xi32>, token
      return
    }
  }
}

// CHECK: %[[OLD:.*]] = tt.atomic_rmw exch, acquire, sys, %{{.*}}, %{{.*}} : (tensor<64x!tt.ptr<i32>>, tensor<64xi32>) -> tensor<64xi32>
