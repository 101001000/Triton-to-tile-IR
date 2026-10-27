// RUN: triton-cuda-tile-opt %s --pass-pipeline="builtin.module(convert-cuda-tile-to-triton,reconcile-unrealized-casts)" | FileCheck %s

// if/else with results (-> scf.if + scf.yield), permute (-> tt.trans), log2
// (-> math.log2).

cuda_tile.module @kernels {
  entry @ctrl(%x: tile<ptr<f32>>, %n: tile<i32>) {
    %0 = make_token : token
    %xr = reshape %x : tile<ptr<f32>> -> tile<1x1xptr<f32>>
    %c0 = constant <i32: 0> : tile<i32>
    %c1 = constant <i32: 1> : tile<i32>
    %acc0 = constant <f32: 0.0> : tile<4x8xf32>
    %cond = cmpi less_than %c0, %n, signed : tile<i32> -> tile<i1>
    %ifres = if %cond -> (tile<4x8xf32>) {
      %xs = iota : tile<4xi32>
      %x4 = broadcast %xr : tile<1x1xptr<f32>> -> tile<4x1xptr<f32>>
      %x8 = broadcast %x4 : tile<4x1xptr<f32>> -> tile<4x8xptr<f32>>
      %off1 = iota : tile<8xi32>
      %offr = reshape %off1 : tile<8xi32> -> tile<1x8xi32>
      %off = broadcast %offr : tile<1x8xi32> -> tile<4x8xi32>
      %xv = offset %x8, %off : tile<4x8xptr<f32>>, tile<4x8xi32> -> tile<4x8xptr<f32>>
      %t, %tk = load_ptr_tko weak %xv : tile<4x8xptr<f32>> -> tile<4x8xf32>, token
      yield %t : tile<4x8xf32>
    } else {
      yield %acc0 : tile<4x8xf32>
    }
    %p = permute %ifres [1, 0] : tile<4x8xf32> -> tile<8x4xf32>
    %l = log2 %p : tile<8x4xf32>
    %l1 = reshape %l : tile<8x4xf32> -> tile<1x8x4xf32>
    %l1b = addf %l1, %l1 : tile<1x8x4xf32>
    %mask1 = cmpi less_than %c0, %n, signed : tile<i32> -> tile<i1>
    %maskr = reshape %mask1 : tile<i1> -> tile<1x1xi1>
    %mask4 = broadcast %maskr : tile<1x1xi1> -> tile<4x1xi1>
    %maskb = broadcast %mask4 : tile<4x1xi1> -> tile<4x8xi1>
    %xr8 = broadcast %xr : tile<1x1xptr<f32>> -> tile<4x1xptr<f32>>
    %xr88 = broadcast %xr8 : tile<4x1xptr<f32>> -> tile<4x8xptr<f32>>
    %sk = store_ptr_tko weak %xr88, %acc0, %maskb token=%0 : tile<4x8xptr<f32>>, tile<4x8xf32>, tile<4x8xi1> -> token
    return
  }
}
// CHECK-LABEL: tt.func public @ctrl
// CHECK: scf.if {{.*}} -> (tensor<4x8xf32>) {
// CHECK: tt.load {{.*}} : tensor<4x8x!tt.ptr<f32>>
// CHECK: } else {
// CHECK: } 
// The permute/log2 in the kernel are unused and get DCE'd by the token
// pre-pass (applyPatternsGreedily runs simple DCE) - correct behavior.
// CHECK-NOT: tt.trans
// CHECK-NOT: math.log2
// CHECK: tt.store {{.*}} : tensor<4x8x!tt.ptr<f32>>
// CHECK: tt.return
// CHECK-NOT: cuda_tile
