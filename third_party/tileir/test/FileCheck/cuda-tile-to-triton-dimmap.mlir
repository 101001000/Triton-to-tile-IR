// RUN: triton-cuda-tile-opt %s --pass-pipeline="builtin.module(convert-cuda-tile-to-triton,reconcile-unrealized-casts)" | FileCheck %s

// A dim_map=[1,0] partition view is a transposed fragment (tile dim0 <- tensor
// dim1). Triton descriptors cannot express a non-innermost-contiguous block,
// so this must lower to a PLAIN masked load whose address math uses the
// permuted shapes/strides: tile dim0 (128 els) walks tensor dim1 (stride 1),
// tile dim1 (64 els) walks tensor dim0 (stride %s).

cuda_tile.module @kernels {
  entry @dimmap_load(%base: tile<ptr<f32>>, %m: tile<i32>, %n: tile<i32>, %s: tile<i32>) {
    %0 = make_token : token
    %assume_b = assume div_by<16>, %base : tile<ptr<f32>>
    %assume_m = assume bounded<0, ?>, %m : tile<i32>
    %assume_n = assume bounded<0, ?>, %n : tile<i32>
    %assume_s = assume bounded<0, ?>, %s : tile<i32>
    %assume_ds = assume div_by<8>, %assume_s : tile<i32>
    %tview = make_tensor_view %assume_b, shape = [%assume_m, %assume_n], strides = [%assume_ds, 1] : tile<i32> -> tensor_view<?x?xf32, strides=[?,1]>
    %bi = constant <i32: 0> : tile<i32>
    %bj = constant <i32: 1> : tile<i32>
    %pview = make_partition_view %tview : partition_view<tile=(128x64), tensor_view<?x?xf32, strides=[?,1]>, dim_map=[1, 0]>
    %tile, %tok = load_view_tko weak %pview[%bi, %bj] : partition_view<tile=(128x64), tensor_view<?x?xf32, strides=[?,1]>, dim_map=[1, 0]>, tile<i32> -> tile<128x64xf32>, token
    return
  }
}
// CHECK-LABEL: tt.func public @dimmap_load
// Tile dim0 (128 els) <-> tensor dim1 (N=%arg2, unit stride); its index is
// coord0*128 + arange(0,128), bounds-checked against %arg2.
// CHECK: %[[C0:.*]] = arith.constant 0 : i32
// CHECK: %[[C128:.*]] = arith.constant 128 : i32
// CHECK: %[[OFF0:.*]] = arith.muli %[[C0]], %[[C128]] : i32
// CHECK: %[[R0:.*]] = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
// CHECK: %[[N0:.*]] = tt.splat %arg2 : i32 -> tensor<128xi32>
// CHECK: arith.cmpi slt, %{{.*}}, %[[N0]] : tensor<128xi32>
// CHECK: arith.muli {{.*}}, %[[C1:.*]] : tensor<128xi64>
// Tile dim1 (64 els) <-> tensor dim0 (M=%arg1, stride from arg3); index is
// coord1*64 + arange(0,64), bounds-checked against %arg1, stride %[[S1]].
// CHECK: %[[C64:.*]] = arith.constant 64 : i32
// CHECK: %[[R1:.*]] = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
// CHECK: %[[M1:.*]] = tt.splat %arg1 : i32 -> tensor<64xi32>
// CHECK: arith.cmpi slt, %{{.*}}, %[[M1]] : tensor<64xi32>
// CHECK: arith.muli {{.*}}, %[[S1:.*]] : tensor<64xi64>
// CHECK: tt.addptr {{.*}} : tensor<128x64x!tt.ptr<f32>>, tensor<128x64xi64>
// CHECK: tt.load %{{.*}}, %{{.*}}, %{{.*}} : tensor<128x64x!tt.ptr<f32>>
// CHECK: tt.return
// CHECK-NOT: cuda_tile
