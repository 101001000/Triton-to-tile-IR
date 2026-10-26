// RUN: triton-cuda-tile-opt %s --pass-pipeline="builtin.module(convert-cuda-tile-to-triton,reconcile-unrealized-casts)" | FileCheck %s

// Scalar/tensor maxi and mini, signed and unsigned.

cuda_tile.module @kernels {
  entry @maxi_test(%arg0: tile<i32>, %arg1: tile<i32>) {
    %cst = constant <i32: 4> : tile<8xi32>
    %1 = maxi %arg0, %arg1 signed : tile<i32>
    %2 = mini %arg0, %arg1 signed : tile<i32>
    %3 = addi %1, %2 : tile<i32>
    %4 = exti %3 signed : tile<i32> -> tile<i64>
    %5 = exti %cst signed : tile<8xi32> -> tile<8xi64>
    return
  }
}
// CHECK-LABEL: tt.func public @maxi_test
// CHECK: arith.maxsi %arg0, %arg1 : i32
// CHECK: arith.minsi %arg0, %arg1 : i32
// CHECK: arith.addi
// CHECK: arith.extsi
// CHECK: arith.extsi {{.*}} : tensor<8xi32> to tensor<8xi64>
// CHECK: tt.return
// CHECK-NOT: cuda_tile
