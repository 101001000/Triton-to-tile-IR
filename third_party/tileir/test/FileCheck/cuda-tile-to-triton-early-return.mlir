// RUN: triton-cuda-tile-opt %s --pass-pipeline="builtin.module(convert-cuda-tile-to-triton,reconcile-unrealized-casts)" -split-input-file | FileCheck %s

// Early-return guards (`if (c) { return } else {}`, as emitted by cuTile for
// grid-boundary checks) cannot be expressed in structured control flow: the
// guard is rewritten as `if (c) { yield } else { <remainder> }`.

// CHECK-LABEL: tt.func public @guarded
module {
  cuda_tile.module @cuda_tile_module {
    entry @guarded(%arg0: tile<ptr<f32>>, %n: tile<i32>) {
      %assume_a = assume div_by<16>, %arg0 : tile<ptr<f32>>
      %c0 = constant <i32: 0> : tile<i32>
      %c1 = constant <i32: 1> : tile<i32>
      // if (n <= 0) { return }
      %le = cmpi less_than_or_equal %n, %c0, signed : tile<i32> -> tile<i1>
      if %le {
        return
      } else {
      }
      %iota = iota : tile<64xi32>
      %rn = reshape %assume_a : tile<ptr<f32>> -> tile<1xptr<f32>>
      %bn = broadcast %rn : tile<1xptr<f32>> -> tile<64xptr<f32>>
      %ptrs = offset %bn, %iota : tile<64xptr<f32>>, tile<64xi32> -> tile<64xptr<f32>>
      %v, %t = load_ptr_tko weak %ptrs : tile<64xptr<f32>> -> tile<64xf32>, token
      %to = store_ptr_tko weak %ptrs, %v : tile<64xptr<f32>>, tile<64xf32> -> token
      return
    }
  }
}

// The guard keeps its condition; the remainder moves into the else branch.
// CHECK: scf.if %{{.*}} {
// CHECK-NEXT: } else {
// CHECK-NOT: tt.func
// CHECK: tt.make_range
// CHECK: tt.load
// CHECK: tt.store
// CHECK-NEXT: }
// CHECK-NEXT: tt.return
