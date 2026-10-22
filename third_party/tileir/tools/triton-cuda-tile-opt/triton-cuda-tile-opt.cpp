#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Support/ToolOutputFile.h"

#include "RegisterTritonCudaTileDialects.h"
#include "cuda_tile/Bytecode/Reader/BytecodeReader.h"
#include "cuda_tile/Dialect/CudaTile/Transforms/Passes.h"

using namespace mlir;

// Runs the given pass pipeline on an in-memory cuda_tile module read from a
// .tilebc bytecode file and prints the resulting MLIR. This bypasses the
// `cuda-tile-translate --cudatilebc-to-mlir` text printer, which has no
// textual form for "padding value without mask" loads.
static LogicalResult
runBytecodePipeline(StringRef inputPath, StringRef pipeline,
                    std::optional<StringRef> outputPath) {
  auto bufferOrErr = llvm::MemoryBuffer::getFile(inputPath);
  if (std::error_code ec = bufferOrErr.getError()) {
    llvm::errs() << "triton-cuda-tile-opt: cannot open '" << inputPath
                 << "': " << ec.message() << "\n";
    return failure();
  }
  llvm::MemoryBufferRef buffer = **bufferOrErr;
  if (!cuda_tile::isTileIRBytecode(buffer)) {
    llvm::errs() << "triton-cuda-tile-opt: '" << inputPath
                 << "' is not cuda_tile bytecode\n";
    return failure();
  }

  DialectRegistry registry;
  registerTritonCudaTileDialects(registry);
  MLIRContext context(registry);
  context.loadAllAvailableDialects();

  OwningOpRef<cuda_tile::ModuleOp> module =
      cuda_tile::readBytecode(buffer, context);
  if (!module)
    return failure();

  // The bytecode's top-level op is `cuda_tile.module`; wrap it in a
  // `builtin.module` so the standard "builtin.module(...)" pipelines apply.
  OpBuilder builder(&context);
  auto wrapper = builder.create<mlir::ModuleOp>(module->getLoc(),
                                                "cuda_tile_wrapper");
  wrapper.getBody()->push_back(module->getOperation());
  (void)module.release(); // ownership moved into the wrapper

  PassManager pm(&context, "builtin.module");
  // The pipeline uses the standard "builtin.module(...)" spelling, but the
  // pass manager is already anchored on builtin.module — strip the wrapper
  // (parsePassPipeline would otherwise nest a second, empty builtin.module).
  if (pipeline.starts_with("builtin.module(") && pipeline.ends_with(")"))
    pipeline = pipeline.drop_front(15).drop_back(1);
  if (!pipeline.empty() &&
      failed(mlir::parsePassPipeline(pipeline, pm)))
    return failure();
  if (failed(pm.run(wrapper.getOperation())))
    return failure();

  if (outputPath && *outputPath != "-") {
    std::error_code ec;
    llvm::raw_fd_ostream outFile(*outputPath, ec, llvm::sys::fs::CD_CreateAlways);
    if (ec) {
      llvm::errs() << "triton-cuda-tile-opt: cannot open output '"
                   << *outputPath << "'\n";
      return failure();
    }
    wrapper.print(outFile);
    outFile << "\n";
    return success();
  }
  wrapper.print(llvm::outs());
  llvm::outs() << "\n";
  return success();
}

int main(int argc, char **argv) {
  // Scan the args for a bytecode input file before handing over to the
  // regular text-MLIR driver: find the first positional argument and the
  // pass pipeline / output overrides.
  StringRef pipeline;
  std::optional<StringRef> outputPath;
  std::optional<StringRef> bytecodeInput;
  for (int i = 1; i < argc; ++i) {
    StringRef arg(argv[i]);
    if (arg == "--pass-pipeline" && i + 1 < argc)
      pipeline = argv[++i];
    else if (arg.consume_front("--pass-pipeline="))
      pipeline = arg;
    else if (arg == "-o" && i + 1 < argc)
      outputPath = argv[++i];
    else if (!arg.starts_with("-") && !bytecodeInput)
      bytecodeInput = arg;
  }
  // Cheap check on the first bytes of the candidate input file.
  if (bytecodeInput) {
    auto bufferOrErr = llvm::MemoryBuffer::getFile(*bytecodeInput,
                                                   /*isText=*/false,
                                                   /*RequiresNullTerminator=*/false);
    if (!bufferOrErr.getError() &&
        cuda_tile::isTileIRBytecode((*bufferOrErr)->getMemBufferRef())) {
      if (failed(runBytecodePipeline(*bytecodeInput, pipeline, outputPath)))
        return 1;
      return 0;
    }
  }

  mlir::DialectRegistry registry;
  registerTritonCudaTileDialects(registry);
  mlir::cuda_tile::registerFuseFMAPass();
  mlir::cuda_tile::registerLoopSplitPass();

  return mlir::asMainReturnCode(mlir::MlirOptMain(
      argc, argv, "Triton-Cuda-Tile test driver\n", registry));
}
