//===- CudaTileToTritonPass.cpp - Convert CUDA Tile IR to Triton IR -------===//
//
// POC reverse translation of `convert-triton-to-cuda-tile`. Supported ops:
//
//   iota            -> tt.make_range
//   constant        -> arith.constant
//   reshape (s ->1) -> tt.splat
//   broadcast (1->N)-> tt.broadcast
//   offset          -> tt.addptr
//   load_ptr_tko    -> tt.load (token dropped)
//   store_ptr_tko   -> tt.store (token dropped)
//   addf/mulf/divf  -> arith.addf/mulf/divf (rounding/ftz modifiers ignored)
//   negf            -> arith.subf 0, x (stock-Triton form)
//   exp             -> math.exp
//   addi/muli/subi  -> arith.addi/muli/subi
//   divi            -> arith.divsi/divui; rounding<positive_inf> (ceil div)
//                      becomes the stock-Triton cdiv idiom (x + y - 1) / y;
//                      other roundings are truncated division
//   remi            -> arith.remsi/remui (signedness preserved)
//   mini            -> arith.minsi/minui
//   cmpi            -> arith.cmpi (predicate + signedness mapped)
//   andi/xori       -> arith.andi/xori
//   select          -> arith.select
//   exti            -> arith.extsi/extui
//   ftof            -> arith.extf/truncf
//   get_tile_block_id -> 3x tt.get_program_id
//   for/continue    -> scf.for/scf.yield
//   mmaf            -> tt.dot
//   make_tensor_view / make_partition_view are kept legal during conversion
//   (they carry the descriptor metadata); load_view_tko/store_view_tko
//   consume the chain to emit tt.make_tensor_desc + tt.descriptor_load/store,
//   and the dead view ops are erased afterwards.
//   get_index_space_shape -> cdiv(shape, tile) per dimension (the index
//   space of a partition view is shape/tile rounded up)
//   assume          -> erased (POC: assumptions are not reconstructed)
//   entry           -> tt.func
//
// Tokens: CUDA Tile uses tokens to order token-ordered (tko) ops; Triton IR
// has no token concept. Since Triton loads/stores are ordered by program
// order, token inputs are dropped and unused token results are discarded. A
// pre-pass rewrites loads/stores to not consume tokens and erases
// `make_token`. Programs that depend on token results (joins/fences) are
// rejected.
//
//===----------------------------------------------------------------------===//

#include <limits>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "CudaTileToTriton/Passes.h"
#include "cuda_tile/Dialect/CudaTile/IR/Dialect.h"
#include "cuda_tile/Dialect/CudaTile/IR/Ops.h"
#include "cuda_tile/Dialect/CudaTile/IR/Types.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

// MLIR pass TableGen uses per-pass macros (GEN_PASS_DEF_*).
namespace mlir {
namespace triton {
#define GEN_PASS_DEF_CONVERTCUDATILETOTRITON
#include "CudaTileToTriton/Passes.h.inc"
#define GEN_PASS_DEF_CUDATILEDROPTOKENS
#include "CudaTileToTriton/Passes.h.inc"
} // namespace triton
} // namespace mlir

using namespace mlir;
using namespace mlir::triton;
namespace tt = ::mlir::triton;

namespace {

//===----------------------------------------------------------------------===//
// Type conversion: tile<SxE> -> tensor<SxE'> (or scalar E' for rank-0 tiles),
// where ptr<E> elements map to !tt.ptr<E>. Token types pass through (they are
// dropped by the op patterns, never converted values are produced).
//===----------------------------------------------------------------------===//

class CudaTileToTritonTypeConverter : public TypeConverter {
  Type rewriterF32;

public:
  explicit CudaTileToTritonTypeConverter(MLIRContext *context)
      : rewriterF32(Float32Type::get(context)) {
    // Types that are already in Triton form (e.g. operands of ops whose
    // producers were converted first) pass through unchanged. Registered
    // first so it is consulted last.
    addConversion([](Type type) -> std::optional<Type> {
      if (isa<RankedTensorType, triton::PointerType, cuda_tile::TokenType,
              IntegerType, FloatType>(type))
        return type;
      // View types stay in CUDA Tile form: the view-defining ops are kept
      // legal during conversion (they carry the descriptor metadata) and are
      // erased once dead.
      if (isa<cuda_tile::TensorViewType, cuda_tile::PartitionViewType,
              cuda_tile::StridedViewType>(type))
        return type;
      return std::nullopt;
    });
    addConversion([this](cuda_tile::TileType tileType) -> std::optional<Type> {
      Type elementType = tileType.getElementType();
      Type tritonElementType = elementType;
      if (auto ptrType = dyn_cast<cuda_tile::PointerType>(elementType))
        tritonElementType = triton::PointerType::get(ptrType.getPointeeType());
      // Triton IR has no tf32 storage type: a tf32 mmaf operand (from a
      // tt.dot with InputPrecision::TF32) maps to f32; ConvertMmaF restores
      // the precision hint on the dot.
      if (isa<FloatTF32Type>(tritonElementType))
        tritonElementType = rewriterF32;
      if (tileType.getShape().empty())
        return tritonElementType;
      return RankedTensorType::get(tileType.getShape(), tritonElementType);
    });
    // Source/target materializations: identity unrealized casts. Needed when
    // the driver remaps a converted value into an op still holding the old
    // type (e.g. a cuda_tile select inside a spliced loop condition region
    // whose operands converted first) -- reconcile-unrealized-casts (in the
    // pipeline) removes the casts once they become identities.
    auto mat = [](OpBuilder &builder, Type type, ValueRange inputs,
                  Location loc) -> Value {
      if (inputs.size() != 1)
        return Value();
      return UnrealizedConversionCastOp::create(builder, loc, type, inputs)
          .getResult(0);
    };
    addSourceMaterialization(mat);
    addTargetMaterialization(mat);
  }
};

//===----------------------------------------------------------------------===//
// Token pre-pass patterns (run before dialect conversion, on tile-typed IR)
//===----------------------------------------------------------------------===//

// Rebuild a load without its token input. The token result is preserved so
// that the op shape is unchanged; the conversion drops it later.
struct DropLoadTokenInput : public OpRewritePattern<cuda_tile::LoadPtrTkoOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult
  matchAndRewrite(cuda_tile::LoadPtrTkoOp op,
                  PatternRewriter &rewriter) const override {
    if (!op.getToken())
      return failure();
    auto newOp = cuda_tile::LoadPtrTkoOp::create(
        rewriter, op.getLoc(), op.getResult().getType(),
        op.getResultToken().getType(), op.getMemoryOrderingSemanticsAttr(),
        op.getMemoryScopeAttr(), op.getSource(), op.getMask(),
        op.getPaddingValue(), /*token=*/nullptr,
        op.getOptimizationHintsAttr());
    rewriter.replaceOp(op, newOp);
    return success();
  }
};

struct DropAtomicRedViewTokenInput
    : public OpRewritePattern<cuda_tile::AtomicRedViewTkoOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult
  matchAndRewrite(cuda_tile::AtomicRedViewTkoOp op,
                  PatternRewriter &rewriter) const override {
    if (!op.getToken())
      return failure();
    auto newOp = cuda_tile::AtomicRedViewTkoOp::create(
        rewriter, op.getLoc(), op.getResultToken().getType(),
        op.getMemoryOrderingSemanticsAttr(), op.getMemoryScopeAttr(),
        op.getView(), op.getIndex(), op.getModeAttr(), op.getValue(),
        /*token=*/nullptr, op.getInboundsAttr());
    rewriter.replaceOp(op, newOp);
    return success();
  }
};

struct DropAtomicRmwTokenInput
    : public OpRewritePattern<cuda_tile::AtomicRMWTkoOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult
  matchAndRewrite(cuda_tile::AtomicRMWTkoOp op,
                  PatternRewriter &rewriter) const override {
    if (!op.getToken())
      return failure();
    auto newOp = cuda_tile::AtomicRMWTkoOp::create(
        rewriter, op.getLoc(), op.getResult().getType(),
        op.getResultToken().getType(), op.getMemoryOrderingSemanticsAttr(),
        op.getMemoryScopeAttr(), op.getPointers(), op.getModeAttr(),
        op.getArg(), op.getMask(), /*token=*/nullptr);
    rewriter.replaceOp(op, newOp);
    return success();
  }
};

struct DropStoreTokenInput
    : public OpRewritePattern<cuda_tile::StorePtrTkoOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult
  matchAndRewrite(cuda_tile::StorePtrTkoOp op,
                  PatternRewriter &rewriter) const override {
    if (!op.getToken())
      return failure();
    auto newOp = cuda_tile::StorePtrTkoOp::create(
        rewriter, op.getLoc(), op.getResultToken().getType(),
        op.getMemoryOrderingSemanticsAttr(), op.getMemoryScopeAttr(),
        op.getDestination(), op.getValue(), op.getMask(), /*token=*/nullptr,
        op.getOptimizationHintsAttr());
    rewriter.replaceOp(op, newOp);
    return success();
  }
};

struct DropLoadViewTokenInput
    : public OpRewritePattern<cuda_tile::LoadViewTkoOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult
  matchAndRewrite(cuda_tile::LoadViewTkoOp op,
                  PatternRewriter &rewriter) const override {
    if (!op.getToken())
      return failure();
    auto newOp = cuda_tile::LoadViewTkoOp::create(
        rewriter, op.getLoc(), op.getTile().getType(),
        op.getResultToken().getType(), op.getMemoryOrderingSemanticsAttr(),
        op.getMemoryScopeAttr(), op.getView(), op.getIndex(),
        /*token=*/nullptr, op.getOptimizationHintsAttr());
    rewriter.replaceOp(op, newOp);
    return success();
  }
};

struct DropStoreViewTokenInput
    : public OpRewritePattern<cuda_tile::StoreViewTkoOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult
  matchAndRewrite(cuda_tile::StoreViewTkoOp op,
                  PatternRewriter &rewriter) const override {
    if (!op.getToken())
      return failure();
    auto newOp = cuda_tile::StoreViewTkoOp::create(
        rewriter, op.getLoc(), op.getResultToken().getType(),
        op.getMemoryOrderingSemanticsAttr(), op.getMemoryScopeAttr(),
        op.getTile(), op.getView(), op.getIndex(), /*token=*/nullptr,
        op.getOptimizationHintsAttr());
    rewriter.replaceOp(op, newOp);
    return success();
  }
};

// Once no load/store consumes tokens, `make_token` is dead.
struct EraseMakeToken : public OpRewritePattern<cuda_tile::MakeTokenOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult
  matchAndRewrite(cuda_tile::MakeTokenOp op,
                  PatternRewriter &rewriter) const override {
    if (!op->getResult(0).use_empty())
      return failure();
    rewriter.eraseOp(op);
    return success();
  }
};

// Ditto for token joins: once the stores dropped their token inputs, the
// join's result is unused.
struct EraseJoinTokens : public OpRewritePattern<cuda_tile::JoinTokensOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult
  matchAndRewrite(cuda_tile::JoinTokensOp op,
                  PatternRewriter &rewriter) const override {
    if (!op->getResult(0).use_empty())
      return failure();
    rewriter.eraseOp(op);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Op conversion patterns
//===----------------------------------------------------------------------===//

struct ConvertIota : public OpConversionPattern<cuda_tile::IotaOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::IotaOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto newResultType =
        dyn_cast<RankedTensorType>(getTypeConverter()->convertType(op.getResult().getType()));
    if (!newResultType || newResultType.getRank() != 1 ||
        !isa<IntegerType>(newResultType.getElementType()))
      return op.emitOpError("POC: iota is only supported on 1-d integer tiles");
    auto elemType = cast<IntegerType>(newResultType.getElementType());
    int64_t n = newResultType.getShape().front();
    if (elemType.getWidth() == 32) {
      rewriter.replaceOpWithNewOp<triton::MakeRangeOp>(op, newResultType,
                                                       /*start=*/0, /*end=*/n);
      return success();
    }
    // tt.make_range only produces i32. Other widths (e.g. i64 offsets) are
    // built from an i32 range and extended/truncated; the range [0, n) is
    // non-negative, so sign extension is exact.
    if (n > std::numeric_limits<int32_t>::max())
      return op.emitOpError("iota length does not fit in an i32 range");
    auto i32Type =
        RankedTensorType::get(newResultType.getShape(), rewriter.getI32Type(),
                              newResultType.getEncoding());
    Value range = triton::MakeRangeOp::create(rewriter, op.getLoc(), i32Type,
                                              /*start=*/0, /*end=*/n);
    if (elemType.getWidth() > 32)
      rewriter.replaceOpWithNewOp<arith::ExtSIOp>(op, newResultType, range);
    else
      rewriter.replaceOpWithNewOp<arith::TruncIOp>(op, newResultType, range);
    return success();
  }
};

struct ConvertConstant : public OpConversionPattern<cuda_tile::ConstantOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::ConstantOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newType = getTypeConverter()->convertType(op.getResult().getType());
    DenseTypedElementsAttr value = op.getValue();
    Attribute newAttr;
    if (auto tensorType = dyn_cast<RankedTensorType>(newType)) {
      // Element type is unchanged, so the payload transfers directly.
      TypedAttr attr = value.isSplat()
                           ? DenseElementsAttr::get(
                                 tensorType, value.getSplatValue<Attribute>())
                           : DenseElementsAttr::getFromRawBuffer(
                                 tensorType, value.getRawData());
      rewriter.replaceOpWithNewOp<arith::ConstantOp>(op, newType, attr);
      return success();
    }
    // Rank-0 tile: scalar constant.
    TypedAttr splat = cast<TypedAttr>(value.getSplatValue<Attribute>());
    if (!splat)
      return op.emitOpError("POC: non-splat rank-0 constant");
    rewriter.replaceOpWithNewOp<arith::ConstantOp>(op, newType, splat);
    return success();
  }
};

// A rank-0 -> rank-1 reshape is the scalar-to-tensor step of the splat that
// `convert-triton-to-cuda-tile` emits for `tt.splat`; any other reshape is a
// general shape change and becomes `tt.reshape`.
// True when `res` is `src` with any number of unit dimensions inserted
// anywhere (source dims kept in order). E.g. [128,8] -> [1,1,128,8].
static bool isUnitDimInsertion(const SmallVectorImpl<int64_t> &src,
                               const SmallVectorImpl<int64_t> &res) {
  if (res.size() <= src.size())
    return false;
  size_t si = 0;
  for (int64_t d : res) {
    if (si < src.size() && src[si] == d)
      ++si;
    else if (d != 1)
      return false;
  }
  return si == src.size();
}

struct ConvertReshape : public OpConversionPattern<cuda_tile::ReshapeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::ReshapeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Use the untyped operand: op.getSource() is a typed accessor that
    // asserts when the clone's operand was converted (e.g. a scalar entry
    // arg tile<f32> -> f32 feeding a reshape). A non-tile operand type
    // means the source is already a converted scalar.
    auto srcType = dyn_cast<cuda_tile::TileType>(op->getOperand(0).getType());
    auto resultType = op.getResult().getType();
    Type newResultType = getTypeConverter()->convertType(resultType);
    if (!srcType || srcType.getShape().empty()) {
      // Scalar source: this is the materialization of a scalar value into a
      // tensor (the splat step of `convert-triton-to-cuda-tile`).
      rewriter.replaceOpWithNewOp<triton::SplatOp>(op, newResultType,
                                                   adaptor.getSource());
      return success();
    }
    if (cast<cuda_tile::TileType>(resultType).getShape().empty()) {
      // Scalar result: the forward pass extracts a scalar from a 1-element
      // tile this way. Triton has no scalar extract, so reshape to (1) and
      // reduce — with a single element the combiner yields it unchanged.
      auto srcTy = cast<RankedTensorType>(adaptor.getSource().getType());
      auto flatTy = RankedTensorType::get({1}, srcTy.getElementType());
      auto flat = tt::ReshapeOp::create(rewriter, op.getLoc(), flatTy,
                                        adaptor.getSource());
      auto red = triton::ReduceOp::create(rewriter, op.getLoc(),
                                          ValueRange{flat}, 0);
      OpBuilder::InsertionGuard guard(rewriter);
      Block *block = rewriter.createBlock(&red.getRegion());
      Type elemTy = srcTy.getElementType();
      BlockArgument a0 = block->addArgument(elemTy, op.getLoc());
      BlockArgument a1 = block->addArgument(elemTy, op.getLoc());
      Value combined;
      if (isa<FloatType>(elemTy))
        combined = arith::AddFOp::create(rewriter, op.getLoc(), a0, a1);
      else
        combined = arith::AddIOp::create(rewriter, op.getLoc(), a0, a1);
      triton::ReduceReturnOp::create(rewriter, op.getLoc(), combined);
      rewriter.replaceOp(op, red.getResult()[0]);
      return success();
    }
    // General tensor->tensor reshape.
    // A reshape that only inserts unit dimensions (in order) is the inverse
    // of tt.expand_dims — the forward pass lowers both expand_dims and
    // reshape to cuda_tile.reshape, losing the distinction. Emitting
    // expand_dims here matters: layout-optimization passes fold reshape
    // results into their consumers by dropping the op, which leaves stores
    // type-inconsistent (observed on the Intel backend: a 128x8 -> 1x1x128x8
    // reshape feeding a store made the store's value/ptr types disagree),
    // while expand_dims is handled as a first-class layout op.
    auto srcShape = srcType.getShape();
    auto resShape = cast<cuda_tile::TileType>(resultType).getShape();
    SmallVector<int64_t> srcVec(srcShape.begin(), srcShape.end());
    SmallVector<int64_t> resVec(resShape.begin(), resShape.end());
    if (isUnitDimInsertion(srcVec, resVec)) {
      Value cur = adaptor.getSource();
      // Walk the result shape; whenever the next result dim is not the next
      // source dim it must be an inserted unit -> expand_dims at that
      // position (source dims are consumed in order, so expanding at the
      // current output position is always correct).
      size_t srcIdx = 0;
      for (int64_t outDim = 0; outDim < (int64_t)resVec.size(); ++outDim) {
        if (srcIdx < srcVec.size() && srcVec[srcIdx] == resVec[outDim]) {
          ++srcIdx;
          continue;
        }
        auto curTy = cast<RankedTensorType>(cur.getType());
        auto interTy = RankedTensorType::get(
            SmallVector<int64_t>(resVec.begin(), resVec.begin() + outDim + 1),
            curTy.getElementType());
        cur = tt::ExpandDimsOp::create(rewriter, op.getLoc(), cur,
                                       rewriter.getI32IntegerAttr(outDim));
        (void)interTy;
      }
      rewriter.replaceOp(op, cur);
      return success();
    }
    rewriter.replaceOpWithNewOp<triton::ReshapeOp>(op, newResultType,
                                                   adaptor.getSource());
    return success();
  }
};

struct ConvertBroadcast : public OpConversionPattern<cuda_tile::BroadcastOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::BroadcastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<triton::BroadcastOp>(op, newResultType,
                                                     adaptor.getSource());
    return success();
  }
};

struct ConvertOffset : public OpConversionPattern<cuda_tile::OffsetOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::OffsetOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<triton::AddPtrOp>(op, newResultType,
                                                  adaptor.getPtr(),
                                                  adaptor.getOffset());
    return success();
  }
};

struct ConvertLoadPtrTko : public OpConversionPattern<cuda_tile::LoadPtrTkoOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::LoadPtrTkoOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // The token input is dropped by the pre-pass; a token result must not be
    // consumed by anything (joins/fences are unsupported).
    if (!op.getResultToken().use_empty())
      return op.emitOpError("POC: used token results are not supported");
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    // Padding only applies where the mask is false: without a mask it is a
    // no-op, so it is dropped.
    Value mask = adaptor.getMask();
    Value padding = mask ? adaptor.getPaddingValue() : Value();
    auto newLoad = triton::LoadOp::create(
        rewriter, op.getLoc(), newResultType, adaptor.getSource(), mask,
        padding, Attribute(), /*isVolatile=*/false);
    // Replace the value result with the tt.load result and drop the token.
    rewriter.replaceOpWithMultiple(op, {{newLoad.getResult()}, {}});
    return success();
  }
};

// Reverse of `convertAtomicModeToCudaTile` in the forward pass.
static triton::RMWOp
convertAtomicRmwModeToTriton(cuda_tile::AtomicRMWMode mode) {
  switch (mode) {
  case cuda_tile::AtomicRMWMode::AND:
    return triton::RMWOp::AND;
  case cuda_tile::AtomicRMWMode::OR:
    return triton::RMWOp::OR;
  case cuda_tile::AtomicRMWMode::XOR:
    return triton::RMWOp::XOR;
  case cuda_tile::AtomicRMWMode::ADD:
    return triton::RMWOp::ADD;
  case cuda_tile::AtomicRMWMode::ADDF:
    return triton::RMWOp::FADD;
  case cuda_tile::AtomicRMWMode::MAX:
    return triton::RMWOp::MAX;
  case cuda_tile::AtomicRMWMode::MIN:
    return triton::RMWOp::MIN;
  case cuda_tile::AtomicRMWMode::UMAX:
    return triton::RMWOp::UMAX;
  case cuda_tile::AtomicRMWMode::UMIN:
    return triton::RMWOp::UMIN;
  case cuda_tile::AtomicRMWMode::XCHG:
    return triton::RMWOp::XCHG;
  }
  llvm_unreachable("unknown cuda_tile atomic RMW mode");
}

// Reverse of `convertMemorySemToCudaTile` in the forward pass.
static triton::MemSemantic
convertAtomicRmwSemToTriton(cuda_tile::MemoryOrderingSemantics sem) {
  switch (sem) {
  case cuda_tile::MemoryOrderingSemantics::WEAK:
  case cuda_tile::MemoryOrderingSemantics::RELAXED:
    return triton::MemSemantic::RELAXED;
  case cuda_tile::MemoryOrderingSemantics::ACQUIRE:
    return triton::MemSemantic::ACQUIRE;
  case cuda_tile::MemoryOrderingSemantics::RELEASE:
    return triton::MemSemantic::RELEASE;
  case cuda_tile::MemoryOrderingSemantics::ACQ_REL:
    return triton::MemSemantic::ACQUIRE_RELEASE;
  }
  llvm_unreachable("unknown cuda_tile memory ordering semantics");
}

// Reverse of `convertMemoryScopeToCudaTile` in the forward pass.
static triton::MemSyncScope
convertAtomicRmwScopeToTriton(cuda_tile::MemoryScope scope) {
  switch (scope) {
  case cuda_tile::MemoryScope::DEVICE:
    return triton::MemSyncScope::GPU;
  case cuda_tile::MemoryScope::TL_BLK:
    return triton::MemSyncScope::CTA;
  case cuda_tile::MemoryScope::SYS:
    return triton::MemSyncScope::SYSTEM;
  default:
    llvm_unreachable("unknown cuda_tile memory scope");
  }
}

struct ConvertAtomicRmwTko
    : public OpConversionPattern<cuda_tile::AtomicRMWTkoOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::AtomicRMWTkoOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // The token input is dropped by the pre-pass; a token result must not be
    // consumed by anything (joins/fences are unsupported).
    if (!op.getResultToken().use_empty())
      return op.emitOpError("POC: used token results are not supported");
    Type newResultType =
        getTypeConverter()->convertType(op.getResult().getType());
    auto newRmw = triton::AtomicRMWOp::create(
        rewriter, op.getLoc(), newResultType,
        convertAtomicRmwModeToTriton(op.getMode()), adaptor.getPointers(),
        adaptor.getArg(), adaptor.getMask(),
        convertAtomicRmwSemToTriton(op.getMemoryOrderingSemantics()),
        convertAtomicRmwScopeToTriton(op.getMemoryScope()));
    // Replace the value result with the tt.atomic_rmw result, drop the token.
    rewriter.replaceOpWithMultiple(op, {{newRmw.getResult()}, {}});
    return success();
  }
};

struct ConvertStorePtrTko
    : public OpConversionPattern<cuda_tile::StorePtrTkoOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::StorePtrTkoOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op.getResultToken().use_empty())
      return op.emitOpError("POC: used token results are not supported");
    if (adaptor.getMask())
      triton::StoreOp::create(rewriter, op.getLoc(), adaptor.getDestination(),
                              adaptor.getValue(), adaptor.getMask());
    else
      triton::StoreOp::create(rewriter, op.getLoc(), adaptor.getDestination(),
                              adaptor.getValue());
    // Drop the token result.
    rewriter.replaceOpWithMultiple(op, {{}});
    return success();
  }
};

// POC: divf rounding modes (approx/full) and flush_to_zero are dropped;
// arith.divf is IEEE-accurate, which is a strict upgrade over `approx`.
struct ConvertDivF : public OpConversionPattern<cuda_tile::DivFOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::DivFOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<arith::DivFOp>(op, newResultType,
                                               adaptor.getLhs(),
                                               adaptor.getRhs());
    return success();
  }
};

struct ConvertAddF : public OpConversionPattern<cuda_tile::AddFOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::AddFOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<arith::AddFOp>(op, newResultType,
                                               adaptor.getLhs(),
                                               adaptor.getRhs());
    return success();
  }
};

struct ConvertMulF : public OpConversionPattern<cuda_tile::MulFOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::MulFOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<arith::MulFOp>(op, newResultType,
                                               adaptor.getLhs(),
                                               adaptor.getRhs());
    return success();
  }
};

// subf: nearest_even is the IEEE default that arith.subf implements; other
// rounding modes are rejected (POC).
struct ConvertSubF : public OpConversionPattern<cuda_tile::SubFOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::SubFOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto rounding = op->getAttrOfType<cuda_tile::RoundingModeAttr>(
        cuda_tile::SubFOp::getRoundingModeAttrName(op->getName()));
    if (rounding &&
        rounding.getValue() != cuda_tile::RoundingMode::NEAREST_EVEN)
      return op.emitOpError("POC: subf rounding modes are not supported");
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<arith::SubFOp>(op, newResultType,
                                               adaptor.getLhs(),
                                               adaptor.getRhs());
    return success();
  }
};

struct ConvertNegF : public OpConversionPattern<cuda_tile::NegFOp> {  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::NegFOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    // Lower to `0 - x` rather than `arith.negf`: stock Triton (e.g. 3.5.1)
    // rejects `arith.negf` in convert-triton-to-tritongpu, and its own
    // frontend emits `subf 0, x` for unary minus.
    auto zero = arith::ConstantOp::create(
        rewriter, op.getLoc(), newResultType,
        rewriter.getZeroAttr(newResultType));
    rewriter.replaceOpWithNewOp<arith::SubFOp>(op, newResultType,
                                               zero.getResult(),
                                               adaptor.getSource());
    return success();
  }
};

struct ConvertExp : public OpConversionPattern<cuda_tile::ExpOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::ExpOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<math::ExpOp>(op, newResultType,
                                             adaptor.getSource());
    return success();
  }
};

// flush_to_zero is dropped: math.exp2 has no ftz control and the stock
// Triton frontend emits plain exp2 for `tl.math.exp2` on fp32.
struct ConvertExp2 : public OpConversionPattern<cuda_tile::Exp2Op> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::Exp2Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<math::Exp2Op>(op, newResultType,
                                              adaptor.getSource());
    return success();
  }
};

struct ConvertFma : public OpConversionPattern<cuda_tile::FmaOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::FmaOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<math::FmaOp>(op, newResultType,
                                             adaptor.getLhs(),
                                             adaptor.getRhs(),
                                             adaptor.getAcc());
    return success();
  }
};

struct ConvertIToF : public OpConversionPattern<cuda_tile::IToFOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::IToFOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    if (op.getSignedness() == cuda_tile::Signedness::Signed)
      rewriter.replaceOpWithNewOp<arith::SIToFPOp>(op, newResultType,
                                                   adaptor.getFrom());
    else
      rewriter.replaceOpWithNewOp<arith::UIToFPOp>(op, newResultType,
                                                   adaptor.getFrom());
    return success();
  }
};

struct ConvertRsqrt : public OpConversionPattern<cuda_tile::RsqrtOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::RsqrtOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<math::RsqrtOp>(op, newResultType,
                                               adaptor.getSource());
    return success();
  }
};

// maxf: propagate_nan matches arith.maximumf semantics; the canonical-nan
// variant matches arith.maxnumf (the forward pass maps them back the same
// way).
struct ConvertMaxF : public OpConversionPattern<cuda_tile::MaxFOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::MaxFOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    if (op.getPropagateNan())
      rewriter.replaceOpWithNewOp<arith::MaximumFOp>(op, newResultType,
                                                     adaptor.getLhs(),
                                                     adaptor.getRhs());
    else
      rewriter.replaceOpWithNewOp<arith::MaxNumFOp>(op, newResultType,
                                                    adaptor.getLhs(),
                                                    adaptor.getRhs());
    return success();
  }
};

struct ConvertGetNumTileBlocks
    : public OpConversionPattern<cuda_tile::GetNumTileBlocksOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::GetNumTileBlocksOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto x = tt::GetNumProgramsOp::create(rewriter, op.getLoc(), 0);
    auto y = tt::GetNumProgramsOp::create(rewriter, op.getLoc(), 1);
    auto z = tt::GetNumProgramsOp::create(rewriter, op.getLoc(), 2);
    rewriter.replaceOpWithMultiple(op, {{x.getResult()},
                                        {y.getResult()},
                                        {z.getResult()}});
    return success();
  }
};

// reduce %x dim=N (...) { combiner } -> tt.reduce %x dim=N (...) { combiner }.
// The combiner block args are signature-converted to element scalars; the
// body ops (and the terminator, via ConvertYield) are converted by the
// driver afterwards. The `identities` attribute is a forward-pass artifact
// and is dropped.
struct ConvertReduce : public OpConversionPattern<cuda_tile::ReduceOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::ReduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto newReduce = triton::ReduceOp::create(rewriter, op.getLoc(),
                                              adaptor.getOperands(),
                                              op.getDim());
    Block *oldBody = &op.getRegion().front();
    // Combiner block args: element scalars (tile<T> -> T).
    TypeConverter::SignatureConversion sigConversion(
        oldBody->getNumArguments());
    for (BlockArgument arg : oldBody->getArguments()) {
      auto tileTy = cast<cuda_tile::TileType>(arg.getType());
      sigConversion.addInputs(arg.getArgNumber(),
                              tileTy.getElementType());
    }
    rewriter.applySignatureConversion(oldBody, sigConversion);
    rewriter.inlineRegionBefore(op.getRegion(), newReduce.getRegion(),
                                newReduce.getRegion().begin());
    // The op was created with an implicit default block; erase it so the
    // region keeps exactly the inlined combiner block.
    Block *extra = &newReduce.getRegion().back();
    if (newReduce.getRegion().getBlocks().size() > 1)
      rewriter.eraseBlock(extra);
    rewriter.replaceOp(op, newReduce.getResults());
    return success();
  }
};

// scan %x dim=N reverse=R (...) { combiner } ->
// tt.scan %x axis=N reverse=R (...) { combiner }.
// Same shape as ConvertReduce: the combiner block args are
// signature-converted to element scalars and the body ops (including the
// terminator, via ConvertYield) are converted by the driver afterwards.
// The `identities` attribute is a forward-pass artifact and is dropped.
struct ConvertScan : public OpConversionPattern<cuda_tile::ScanOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::ScanOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto newScan = triton::ScanOp::create(rewriter, op.getLoc(),
                                          adaptor.getOperands(), op.getDim(),
                                          op.getReverse());
    Block *oldBody = &op.getRegion().front();
    TypeConverter::SignatureConversion sigConversion(
        oldBody->getNumArguments());
    for (BlockArgument arg : oldBody->getArguments()) {
      auto tileTy = cast<cuda_tile::TileType>(arg.getType());
      sigConversion.addInputs(arg.getArgNumber(), tileTy.getElementType());
    }
    rewriter.applySignatureConversion(oldBody, sigConversion);
    rewriter.inlineRegionBefore(op.getRegion(), newScan.getRegion(),
                                newScan.getRegion().begin());
    rewriter.replaceOp(op, newScan.getResults());
    return success();
  }
};

struct ConvertAddI : public OpConversionPattern<cuda_tile::AddIOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::AddIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<arith::AddIOp>(op, newResultType,
                                               adaptor.getLhs(),
                                               adaptor.getRhs());
    return success();
  }
};

struct ConvertMulI : public OpConversionPattern<cuda_tile::MulIOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::MulIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<arith::MulIOp>(op, newResultType,
                                               adaptor.getLhs(),
                                               adaptor.getRhs());
    return success();
  }
};

struct ConvertExtI : public OpConversionPattern<cuda_tile::ExtIOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::ExtIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    if (op.getSignedness() == cuda_tile::Signedness::Signed)
      rewriter.replaceOpWithNewOp<arith::ExtSIOp>(op, newResultType,
                                                  adaptor.getFrom());
    else
      rewriter.replaceOpWithNewOp<arith::ExtUIOp>(op, newResultType,
                                                  adaptor.getFrom());
    return success();
  }
};

struct ConvertTruncI : public OpConversionPattern<cuda_tile::TruncIOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::TruncIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<arith::TruncIOp>(op, newResultType,
                                                 adaptor.getFrom());
    return success();
  }
};

struct ConvertIntToPtr
    : public OpConversionPattern<cuda_tile::IntToPtrOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::IntToPtrOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // The group-gemm kernels receive int64 base pointers and materialize
    // typed pointers with int_to_ptr; the forward pass maps
    // tt.int_to_ptr here 1:1.
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<triton::IntToPtrOp>(op, newResultType,
                                                    adaptor.getSource());
    return success();
  }
};

struct ConvertFToF : public OpConversionPattern<cuda_tile::FToFOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::FToFOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Untyped operand (see ConvertReshape); the result type is original.
    // The operand may already carry the converted tensor type when its
    // producer was converted first (e.g. tf32->f32 casts emitted by
    // ConvertMmaF), so read the element width from either type form.
    Type fromTy = op->getOperand(0).getType();
    auto fromTileTy = dyn_cast<cuda_tile::TileType>(fromTy);
    unsigned fromWidth =
        fromTileTy ? fromTileTy.getElementType().getIntOrFloatBitWidth()
                   : cast<RankedTensorType>(fromTy)
                         .getElementType()
                         .getIntOrFloatBitWidth();
    auto toType = cast<cuda_tile::TileType>(op.getResult().getType());
    unsigned toWidth = toType.getElementType().getIntOrFloatBitWidth();
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    // f32 <-> tf32 casts (the forward pass's round-to-tf32 idiom around a
    // tf32 mma) have no Triton IR equivalent: tf32 has no storage type.
    // The dot's InputPrecision::TF32 hint reproduces the operand rounding,
    // so these become identities. (Skipping the result-side rounding is
    // exact for the widening and only *improves* precision on the round.)
    bool fromTF32 = fromTileTy && isa<FloatTF32Type>(fromTileTy.getElementType());
    bool toTF32 = isa<FloatTF32Type>(toType.getElementType());
    if (fromTF32 || toTF32) {
      // tf32 is carried as f32. Only the f32 <-> tf32 rounding is an
      // identity; other sources/destinations (e.g. bf16 -> tf32 operands of
      // a tf32 mmaf) still need the f32 widening/narrowing, which is exact
      // for bf16/f16 -> tf32.
      Value from = adaptor.getFrom();
      auto fromTensorTy = cast<RankedTensorType>(from.getType());
      auto toTensorTy = cast<RankedTensorType>(newResultType);
      unsigned convFrom = fromTensorTy.getElementTypeBitWidth();
      unsigned convTo = toTensorTy.getElementTypeBitWidth();
      if (fromTensorTy.getElementType() == toTensorTy.getElementType()) {
        if (toTF32 && !fromTF32 && toTensorTy.getElementType().isF32()) {
          // f32 -> tf32: round the mantissa to 10 bits explicitly
          // (round-to-nearest, ties away; cvt.rna.tf32.f32). Triton's tf32
          // dot truncates its f32 operands instead, which loses up to one
          // tf32 ulp per operand and drifts from cuTile/cuBLAS results.
          Location loc = op.getLoc();
          auto i32Ty = RankedTensorType::get(toTensorTy.getShape(),
                                             rewriter.getI32Type(),
                                             toTensorTy.getEncoding());
          auto splatI32 = [&](int32_t v) -> Value {
            return arith::ConstantOp::create(
                rewriter, loc, i32Ty,
                DenseElementsAttr::get(i32Ty, rewriter.getI32IntegerAttr(v)));
          };
          Value bits = triton::BitcastOp::create(rewriter, loc, i32Ty, from);
          bits = arith::AddIOp::create(rewriter, loc, bits, splatI32(0x1000));
          bits = arith::AndIOp::create(rewriter, loc, bits,
                                       splatI32((int32_t)0xFFFFE000u));
          rewriter.replaceOpWithNewOp<triton::BitcastOp>(op, toTensorTy, bits);
        } else {
          rewriter.replaceOp(op, from);
        }
      } else if (convTo > convFrom)
        rewriter.replaceOpWithNewOp<arith::ExtFOp>(op, newResultType, from);
      else
        rewriter.replaceOpWithNewOp<arith::TruncFOp>(op, newResultType, from);
      return success();
    }
    // FP8 conversions: arith.extf/truncf to or from 8-bit floats have no
    // LLVM lowering in Triton ('llvm.fptrunc' rejects f8 types). tt.fp_to_fp
    // is the portable form each backend lowers natively or by emulation;
    // narrowing needs an explicit rounding mode (RTNE, as cuTile's ftof).
    if (fromWidth <= 8 || toWidth <= 8) {
      triton::RoundingModeAttr rounding;
      if (toWidth < fromWidth)
        rounding = triton::RoundingModeAttr::get(rewriter.getContext(),
                                                 triton::RoundingMode::RTNE);
      rewriter.replaceOpWithNewOp<triton::FpToFpOp>(op, newResultType,
                                                    adaptor.getFrom(),
                                                    rounding);
      return success();
    }
    if (toWidth > fromWidth)
      rewriter.replaceOpWithNewOp<arith::ExtFOp>(op, newResultType,
                                                 adaptor.getFrom());
    else
      rewriter.replaceOpWithNewOp<arith::TruncFOp>(op, newResultType,
                                                   adaptor.getFrom());
    return success();
  }
};

struct ConvertGetTileBlockId
    : public OpConversionPattern<cuda_tile::GetTileBlockIdOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::GetTileBlockIdOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto x = tt::GetProgramIdOp::create(rewriter, op.getLoc(), 0);
    auto y = tt::GetProgramIdOp::create(rewriter, op.getLoc(), 1);
    auto z = tt::GetProgramIdOp::create(rewriter, op.getLoc(), 2);
    rewriter.replaceOpWithMultiple(op, {{x.getResult()},
                                        {y.getResult()},
                                        {z.getResult()}});
    return success();
  }
};

//===--- Scalar integer/float ops ---===//

struct ConvertSubI : public OpConversionPattern<cuda_tile::SubIOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::SubIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<arith::SubIOp>(op, newResultType,
                                               adaptor.getLhs(),
                                               adaptor.getRhs());
    return success();
  }
};

// Divi with rounding<positive_inf> is a ceiling division; emit the same
// idiom stock Triton uses for `tl.cdiv` (x + y - 1) / y. Other roundings
// become plain (truncated) integer division.
struct ConvertDivI : public OpConversionPattern<cuda_tile::DivIOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::DivIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    bool isSigned = op.getSignedness() == cuda_tile::Signedness::Signed;
    auto rounding = op->getAttrOfType<cuda_tile::RoundingModeAttr>(
        cuda_tile::DivIOp::getRoundingAttrName(op->getName()));
    if (!isSigned && rounding &&
        rounding.getValue() != cuda_tile::RoundingMode::ZERO)
      return op.emitOpError("POC: unsigned divi with non-zero rounding is "
                            "not supported");
    if (isSigned && rounding &&
        rounding.getValue() == cuda_tile::RoundingMode::POSITIVE_INF) {
      // cdiv idiom: (x + (y - 1)) / y.
      auto one = arith::ConstantOp::create(
          rewriter, op.getLoc(), newResultType, rewriter.getIntegerAttr(
              cast<IntegerType>(newResultType), 1));
      auto ym1 = arith::SubIOp::create(rewriter, op.getLoc(),
                                       adaptor.getRhs(), one.getResult());
      auto xs = arith::AddIOp::create(rewriter, op.getLoc(),
                                      adaptor.getLhs(), ym1.getResult());
      rewriter.replaceOpWithNewOp<arith::DivSIOp>(op, newResultType,
                                                  xs.getResult(),
                                                  adaptor.getRhs());
      return success();
    }
    if (isSigned)
      rewriter.replaceOpWithNewOp<arith::DivSIOp>(op, newResultType,
                                                  adaptor.getLhs(),
                                                  adaptor.getRhs());
    else
      rewriter.replaceOpWithNewOp<arith::DivUIOp>(op, newResultType,
                                                  adaptor.getLhs(),
                                                  adaptor.getRhs());
    return success();
  }
};

struct ConvertRemI : public OpConversionPattern<cuda_tile::RemIOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::RemIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    if (op.getSignedness() == cuda_tile::Signedness::Signed)
      rewriter.replaceOpWithNewOp<arith::RemSIOp>(op, newResultType,
                                                  adaptor.getLhs(),
                                                  adaptor.getRhs());
    else
      rewriter.replaceOpWithNewOp<arith::RemUIOp>(op, newResultType,
                                                  adaptor.getLhs(),
                                                  adaptor.getRhs());
    return success();
  }
};

struct ConvertMinI : public OpConversionPattern<cuda_tile::MinIOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::MinIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    if (op.getSignedness() == cuda_tile::Signedness::Signed)
      rewriter.replaceOpWithNewOp<arith::MinSIOp>(op, newResultType,
                                                  adaptor.getLhs(),
                                                  adaptor.getRhs());
    else
      rewriter.replaceOpWithNewOp<arith::MinUIOp>(op, newResultType,
                                                  adaptor.getLhs(),
                                                  adaptor.getRhs());
    return success();
  }
};

struct ConvertMaxI : public OpConversionPattern<cuda_tile::MaxIOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::MaxIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    if (op.getSignedness() == cuda_tile::Signedness::Signed)
      rewriter.replaceOpWithNewOp<arith::MaxSIOp>(op, newResultType,
                                                  adaptor.getLhs(),
                                                  adaptor.getRhs());
    else
      rewriter.replaceOpWithNewOp<arith::MaxUIOp>(op, newResultType,
                                                  adaptor.getLhs(),
                                                  adaptor.getRhs());
    return success();
  }
};

struct ConvertCmpI : public OpConversionPattern<cuda_tile::CmpIOp> {
  using OpConversionPattern::OpConversionPattern;

  static arith::CmpIPredicate mapPredicate(cuda_tile::ComparisonPredicate pred,
                                           bool isSigned) {
    switch (pred) {
    case cuda_tile::ComparisonPredicate::EQUAL:
      return arith::CmpIPredicate::eq;
    case cuda_tile::ComparisonPredicate::NOT_EQUAL:
      return arith::CmpIPredicate::ne;
    case cuda_tile::ComparisonPredicate::LESS_THAN:
      return isSigned ? arith::CmpIPredicate::slt : arith::CmpIPredicate::ult;
    case cuda_tile::ComparisonPredicate::LESS_THAN_OR_EQUAL:
      return isSigned ? arith::CmpIPredicate::sle : arith::CmpIPredicate::ule;
    case cuda_tile::ComparisonPredicate::GREATER_THAN:
      return isSigned ? arith::CmpIPredicate::sgt : arith::CmpIPredicate::ugt;
    case cuda_tile::ComparisonPredicate::GREATER_THAN_OR_EQUAL:
      return isSigned ? arith::CmpIPredicate::sge : arith::CmpIPredicate::uge;
    }
    llvm_unreachable("unknown comparison predicate");
  }

  LogicalResult
  matchAndRewrite(cuda_tile::CmpIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    bool isSigned = op.getSignedness() == cuda_tile::Signedness::Signed;
    rewriter.replaceOpWithNewOp<arith::CmpIOp>(
        op, mapPredicate(op.getComparisonPredicate(), isSigned), adaptor.getLhs(),
        adaptor.getRhs());
    return success();
  }
};

struct ConvertCmpF : public OpConversionPattern<cuda_tile::CmpFOp> {
  using OpConversionPattern::OpConversionPattern;

  // Exact inverse of the forward pass's arith.cmpf -> cuda_tile.cmpf mapping.
  static arith::CmpFPredicate
  mapPredicate(cuda_tile::ComparisonPredicate pred,
               cuda_tile::ComparisonOrdering ordering) {
    bool unordered = ordering == cuda_tile::ComparisonOrdering::UNORDERED;
    switch (pred) {
    case cuda_tile::ComparisonPredicate::EQUAL:
      return unordered ? arith::CmpFPredicate::UEQ : arith::CmpFPredicate::OEQ;
    case cuda_tile::ComparisonPredicate::NOT_EQUAL:
      return unordered ? arith::CmpFPredicate::UNE : arith::CmpFPredicate::ONE;
    case cuda_tile::ComparisonPredicate::LESS_THAN:
      return unordered ? arith::CmpFPredicate::ULT : arith::CmpFPredicate::OLT;
    case cuda_tile::ComparisonPredicate::LESS_THAN_OR_EQUAL:
      return unordered ? arith::CmpFPredicate::ULE : arith::CmpFPredicate::OLE;
    case cuda_tile::ComparisonPredicate::GREATER_THAN:
      return unordered ? arith::CmpFPredicate::UGT : arith::CmpFPredicate::OGT;
    case cuda_tile::ComparisonPredicate::GREATER_THAN_OR_EQUAL:
      return unordered ? arith::CmpFPredicate::UGE : arith::CmpFPredicate::OGE;
    }
    llvm_unreachable("unknown comparison predicate");
  }

  LogicalResult
  matchAndRewrite(cuda_tile::CmpFOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<arith::CmpFOp>(
        op, mapPredicate(op.getComparisonPredicate(), op.getComparisonOrdering()),
        adaptor.getLhs(), adaptor.getRhs());
    return success();
  }
};

struct ConvertAndI : public OpConversionPattern<cuda_tile::AndIOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::AndIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<arith::AndIOp>(op, newResultType,
                                               adaptor.getLhs(),
                                               adaptor.getRhs());
    return success();
  }
};

struct ConvertOrI : public OpConversionPattern<cuda_tile::OrIOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::OrIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<arith::OrIOp>(op, newResultType,
                                              adaptor.getLhs(),
                                              adaptor.getRhs());
    return success();
  }
};

struct ConvertShRI : public OpConversionPattern<cuda_tile::ShRIOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::ShRIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // The forward pass maps arith.shrsi (Signed) and arith.shrui (Unsigned)
    // to the same cuda_tile.shri; the signedness attribute picks the inverse.
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    if (op.getSignedness() == cuda_tile::Signedness::Signed)
      rewriter.replaceOpWithNewOp<arith::ShRSIOp>(op, newResultType,
                                                  adaptor.getLhs(),
                                                  adaptor.getRhs());
    else
      rewriter.replaceOpWithNewOp<arith::ShRUIOp>(op, newResultType,
                                                  adaptor.getLhs(),
                                                  adaptor.getRhs());
    return success();
  }
};

struct ConvertShLI : public OpConversionPattern<cuda_tile::ShLIOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::ShLIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<arith::ShLIOp>(op, newResultType,
                                               adaptor.getLhs(),
                                               adaptor.getRhs());
    return success();
  }
};

struct ConvertXOrI : public OpConversionPattern<cuda_tile::XOrIOp> {  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::XOrIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<arith::XOrIOp>(op, newResultType,
                                               adaptor.getLhs(),
                                               adaptor.getRhs());
    return success();
  }
};

struct ConvertSelect : public OpConversionPattern<cuda_tile::SelectOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::SelectOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<arith::SelectOp>(op, adaptor.getCond(),
                                                 adaptor.getValIfTrue(),
                                                 adaptor.getValIfFalse());
    return success();
  }
};

//===--- Control flow ---===//

struct ConvertContinue : public OpConversionPattern<cuda_tile::ContinueOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::ContinueOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<scf::YieldOp>(op, adaptor.getOperands());
    return success();
  }
};

struct ConvertYield : public OpConversionPattern<cuda_tile::YieldOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::YieldOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (isa<triton::ReduceOp>(op->getParentOp())) {
      // Terminator of a tt.reduce combiner.
      rewriter.replaceOpWithNewOp<triton::ReduceReturnOp>(op,
                                                          adaptor.getOperands());
      return success();
    }
    if (isa<triton::ScanOp>(op->getParentOp())) {
      // Terminator of a tt.scan combiner.
      rewriter.replaceOpWithNewOp<triton::ScanReturnOp>(op,
                                                        adaptor.getOperands());
      return success();
    }
    rewriter.replaceOpWithNewOp<scf::YieldOp>(op, adaptor.getOperands());
    return success();
  }
};

struct ConvertForOp : public OpConversionPattern<cuda_tile::ForOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::ForOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto lb = adaptor.getLowerBound();
    auto ub = adaptor.getUpperBound();
    if (!isa<IntegerType>(lb.getType()) || !isa<IntegerType>(ub.getType()))
      return op.emitOpError("POC: for bounds must be scalar integers");

    // Create the loop with an empty body, then splice in the original body
    // (with a signature conversion so block args get Triton types).
    auto newFor = rewriter.create<scf::ForOp>(
        loc, lb, ub, adaptor.getStep(), adaptor.getInitValues(),
        [](OpBuilder &, Location, Value, ValueRange) {});

    TypeConverter::SignatureConversion sigConversion(
        op.getRegion().front().getNumArguments());
    if (failed(getTypeConverter()->convertSignatureArgs(
            op.getRegion().front().getArgumentTypes(), sigConversion)))
      return op.emitOpError("failed to convert loop signature");
    rewriter.applySignatureConversion(&op.getRegion().front(), sigConversion);
    rewriter.inlineRegionBefore(op.getRegion(), newFor.getRegion(),
                                newFor.getRegion().begin());
    // Drop the auto-created empty body block (it only holds the default
    // terminator).
    rewriter.eraseBlock(&newFor.getRegion().back());
    rewriter.replaceOp(op, newFor.getResults());
    return success();
  }
};

struct ConvertLoop : public OpConversionPattern<cuda_tile::LoopOp> {
  using OpConversionPattern::OpConversionPattern;

  // cuda_tile.loop is a while-shaped loop with an explicit `break`:
  //   loop iter_values(%a = init) {
  //     ...cond computation producing %c (tile<i1>)...
  //     if %c {} else { break %a }      // exit with the current values
  //     ...body...
  //     continue %newvals
  //   }
  // Lower to scf.while: the cond computation splices into the condition
  // region, the body into the after region. The break values must be the
  // iter args themselves (exit = current values = scf.while's exit
  // semantics); the token pre-pass has already dropped token plumbing.
  // Values crossing the region boundaries (the scf.condition operand, the
  // yield values) are bridged with unrealized_conversion_casts -- the driver
  // converts the producers, turning them into identities, and
  // reconcile-unrealized-casts (already in the pipeline) removes them.
  LogicalResult
  matchAndRewrite(cuda_tile::LoopOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Block *body = &op.getRegion().front();

    // Locate the break-if: an if whose else region terminates with break.
    cuda_tile::IfOp breakIf = nullptr;
    for (Operation &o : body->without_terminator())
      if (auto ifOp = dyn_cast<cuda_tile::IfOp>(&o)) {
        if (ifOp->getNumRegions() < 2)
          continue;
        auto &elseReg = ifOp->getRegion(1);
        if (!elseReg.empty() &&
            isa<cuda_tile::BreakOp>(elseReg.front().getTerminator())) {
          if (breakIf)
            return op.emitOpError("POC: multiple break-ifs in loop");
          breakIf = ifOp;
        }
      }
    if (!breakIf)
      return op.emitOpError("POC: loop without recognized break-if");

    // The break values must be exactly the body args (current iter values).
    auto breakTerm = cast<cuda_tile::BreakOp>(
        breakIf->getRegion(1).front().getTerminator());
    if (breakTerm.getOperands().size() != body->getNumArguments())
      return op.emitOpError("POC: break values must be the iter args");
    for (auto [i, v] : llvm::enumerate(breakTerm.getOperands()))
      if (v != body->getArgument(i))
        return op.emitOpError("POC: break values must be the iter args");

    SmallVector<Type> resultTypes;
    if (failed(getTypeConverter()->convertTypes(op->getResultTypes(),
                                                resultTypes)))
      return failure();

    // Erase the break-if up front: its semantics become the while's
    // condition. Its condition operand (the cond-if's tile-typed result)
    // must not survive into the converted IR, where that result is i1.
    Value condValue = breakIf.getCondition();
    rewriter.eraseOp(breakIf);

    // Convert the body args once; the splice remaps uses to the new regions'
    // args (same converted types).
    TypeConverter::SignatureConversion sigConversion(
        body->getNumArguments());
    if (failed(getTypeConverter()->convertSignatureArgs(
            body->getArgumentTypes(), sigConversion)))
      return failure();

    auto whileOp = scf::WhileOp::create(
        rewriter, op.getLoc(), resultTypes, adaptor.getOperands(),
        [&](OpBuilder &b, Location loc, ValueRange beforeArgs) {
          // Condition region: clone the ops before the break-if, then
          // scf.condition with a converted condition value.
          IRMapping condMap;
          for (auto [i, arg] : llvm::enumerate(body->getArguments()))
            condMap.map(body->getArgument(i), beforeArgs[i]);
          Value cond;
          SetVector<Operation *> condOps;
          for (Operation &o : body->getOperations()) {
            if (&o == breakIf)
              break;
            condOps.insert(&o);
          }
          for (Operation *o : condOps) {
            Operation *clone = rewriter.clone(*o, condMap);
            for (auto [oldR, newR] :
                 llvm::zip(o->getResults(), clone->getResults()))
              condMap.map(oldR, newR);
          }
          cond = condMap.lookupOrDefault(condValue);
          Type condTy = getTypeConverter()->convertType(condValue.getType());
          Value condConverted = UnrealizedConversionCastOp::create(
                                    rewriter, loc, condTy, cond)
                                    .getResult(0);
          scf::ConditionOp::create(rewriter, loc, condConverted, beforeArgs);
        },
        [&](OpBuilder &b, Location loc, ValueRange afterArgs) {
          // After region: clone the ops after the break-if; the trailing
          // continue provides the yield values.
          IRMapping bodyMap;
          for (auto [i, arg] : llvm::enumerate(body->getArguments()))
            bodyMap.map(body->getArgument(i), afterArgs[i]);
          bool afterBreak = false;
          SmallVector<Value> yieldVals;
          for (Operation &o : body->getOperations()) {
            if (&o == breakIf) {
              afterBreak = true;
              continue;
            }
            if (isa<cuda_tile::ContinueOp>(&o))
              continue;
            if (!afterBreak)
              continue; // cond-section op: already cloned above
            Operation *clone = rewriter.clone(o, bodyMap);
            for (auto [oldR, newR] :
                 llvm::zip(o.getResults(), clone->getResults()))
              bodyMap.map(oldR, newR);
          }
          auto cont = cast<cuda_tile::ContinueOp>(body->getTerminator());
          for (Value v : cont.getOperands()) {
            // Map through bodyMap: the operand is defined in the old body;
            // the yield must reference the AFTER-region clone.
            Value mapped = bodyMap.lookupOrDefault(v);
            Type convTy = getTypeConverter()->convertType(mapped.getType());
            yieldVals.push_back(UnrealizedConversionCastOp::create(
                                    rewriter, loc, convTy, mapped)
                                    .getResult(0));
          }
          scf::YieldOp::create(rewriter, loc, yieldVals);
        });
    // Values yielded but not defined in the after region (e.g. from the
    // cond section) would be dangling; the clone maps handle body args and
    // dominating values, which covers the generated kernels.
    if (getenv("DUMP_LOOP")) {
      llvm::errs() << "=== CONVERTED LOOP ===\n" << *whileOp.getOperation() << "\n";
    }
    if (getenv("DUMP_LOOP")) {
      llvm::errs() << "=== LOOP results remaining uses: " << op->getNumResults() << "\\n";
      for (unsigned r = 0; r < op->getNumResults(); ++r)
        llvm::errs() << "  result " << r << " use_empty=" << op->getResult(r).use_empty()
                     << " uses=" << op->getResult(r).getNumUses() << "\\n";
      for (unsigned r = 0; r < op->getNumResults(); ++r)
        for (Operation *u : op->getResult(r).getUsers()) {
          std::string uname = u->getName().getStringRef().str();
          llvm::errs() << "  result " << r << " USED BY " << uname;
          if (uname == "cuda_tile.if") {
            bool zeroRes = cast<cuda_tile::IfOp>(u)->getNumResults() == 0;
            llvm::errs() << " [zeroResults=" << zeroRes << "]";
          }
          llvm::errs() << "\n";
        }
      Operation *p = whileOp.getOperation()->getParentOp();
      while (p) {
        llvm::errs() << "  PARENT: " << p->getName() << "\\n";
        p = p->getParentOp();
      }
      // find dangling operands: uses whose defining value is not visible
      op->walk([&](Operation *o) {
        for (Value v : o->getOperands()) {
          Operation *def = v.getDefiningOp();
          if (def) {
            // fine if the def dominates the use: def's region is an ancestor
            // of (or is) the use's region, or the def is outside the while
            Region *defR = def->getParentRegion();
            Region *useR = o->getParentRegion();
            if (defR == useR || defR->isAncestor(useR))
              continue;
            llvm::errs() << "SUSPECT def-region use in " << o->getName()
                         << " of value from " << def->getName() << "\\n";
            continue;
          }
          auto ba = dyn_cast<BlockArgument>(v);
          Region *argR = ba ? ba.getParentRegion() : nullptr;
          Region *useR = o->getParentRegion();
          if (argR && (argR == useR || argR->isAncestor(useR)))
            continue;
          llvm::errs() << "DANGLING arg-use in " << o->getName();
          if (ba) {
            llvm::errs() << " arg#" << ba.getArgNumber() << " of region in op "
                         << argR->getParentOp()->getName();
            if (argR->getParentOp() == whileOp.getOperation())
              llvm::errs() << " [THE WHILE]";
          }
          llvm::errs() << "\\n";
        }
      });
    }
    if (getenv("DUMP_LOOP"))
      llvm::errs() << "=== CONVERTLOOP DONE for loop with " << op->getNumResults() << " results\\n";
    rewriter.replaceOp(op, whileOp->getResults());
    if (getenv("DUMP_LOOP")) {
      llvm::errs() << "=== CONVERTLOOP replaceOp complete\\n";
      if (getenv("DUMP_LOOP_FUNC"))
        llvm::errs() << *whileOp.getOperation()->getParentOp()->getParentOp() << "\\n";
    }
    return success();
  }
};

//===--- Dot ---===////===--- Dot ---===//

struct ConvertMmaF : public OpConversionPattern<cuda_tile::MmaFOp> {
  std::string f32DotMode;

  ConvertMmaF(const TypeConverter &converter, MLIRContext *context,
              std::string f32DotMode)
      : OpConversionPattern<cuda_tile::MmaFOp>(converter, context),
        f32DotMode(std::move(f32DotMode)) {}

  LogicalResult
  matchAndRewrite(cuda_tile::MmaFOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op->getResult(0).getType());
    Location loc = op.getLoc();

    // The forward pass lowers a tt.dot with f32 operands and
    // InputPrecision::TF32 to a single mmaf whose operands are converted to
    // tf32 (the acc stays f32). Invert: upcast the tf32 operands back to f32
    // (exact) and emit tt.dot with TF32 input precision, which rounds them
    // to tf32 again — identical math. mmafs with native f16/bf16/f32
    // operands keep IEEE precision.
    Value lhs = adaptor.getLhs();
    Value rhs = adaptor.getRhs();
    triton::InputPrecision inputPrecision = triton::InputPrecision::IEEE;
    // Untyped operand access + dyn_cast: the typed accessors assert when a
    // producer was already converted and the operand now carries a Triton
    // tensor type. A tf32 mmaf operand (from a tt.dot with
    // InputPrecision::TF32; the type converter maps tf32 tiles to f32
    // tensors) restores the precision hint on the dot — the backend rounds
    // the f32 operands to tf32 for the MMA, matching the original math.
    auto lhsSrcTileTy =
        dyn_cast<cuda_tile::TileType>(op->getOperand(0).getType());
    if (lhsSrcTileTy &&
        isa<FloatTF32Type>(lhsSrcTileTy.getElementType()))
      inputPrecision = triton::InputPrecision::TF32;
    auto inputPrecisionAttr =
        triton::InputPrecisionAttr::get(rewriter.getContext(), inputPrecision);

    // Small-K dots: Triton's MMA path requires K * bitwidth >= 256 (K >= 16
    // for 16-bit operands) and asserts otherwise; cuTile's mmaf accepts any
    // K (e.g. K=1 outer products in split-KV decode). Tensor cores do not
    // help at such K anyway, so lower these exactly as a broadcasted
    // multiply + sum over K in the accumulator type:
    //   acc + sum_k a[:, k, None] * b[None, k, :]
    auto lhsTensorTy = dyn_cast<RankedTensorType>(lhs.getType());
    auto rhsTensorTy = dyn_cast<RankedTensorType>(rhs.getType());
    auto accTensorTy = dyn_cast<RankedTensorType>(adaptor.getAcc().getType());
    if (lhsTensorTy && rhsTensorTy && accTensorTy &&
        lhsTensorTy.getRank() == 2 && rhsTensorTy.getRank() == 2) {
      int64_t m = lhsTensorTy.getShape()[0];
      int64_t k = lhsTensorTy.getShape()[1];
      int64_t n = rhsTensorTy.getShape()[1];
      unsigned bits = lhsTensorTy.getElementTypeBitWidth();
      if (inputPrecision == triton::InputPrecision::TF32)
        bits = 32;
      if (bits > 0 && k * (int64_t)bits < 256)
        return lowerSmallKDot(op, lhs, rhs, adaptor.getAcc(), m, k, n,
                              accTensorTy, rewriter);

      // Emulate f32/tf32 dots via bf16 matrix cores on targets without native
      // f32/tf32 tensor/matrix instructions (e.g. AMD RDNA4 gfx1201).
      if ((f32DotMode == "bf16x3" || f32DotMode == "bf16") &&
          lhsTensorTy.getElementType().isF32() &&
          rhsTensorTy.getElementType().isF32() &&
          accTensorTy.getElementType().isF32() && k >= 16) {
        return lowerF32DotViaBF16(op, lhs, rhs, adaptor.getAcc(), lhsTensorTy,
                                  rhsTensorTy, accTensorTy,
                                  f32DotMode == "bf16x3", rewriter);
      }
    }

    rewriter.replaceOpWithNewOp<triton::DotOp>(op, newResultType, lhs, rhs,
                                               adaptor.getAcc(),
                                               inputPrecisionAttr);
    return success();
  }

private:
  static LogicalResult
  lowerF32DotViaBF16(cuda_tile::MmaFOp op, Value lhs, Value rhs, Value acc,
                     RankedTensorType lhsTy, RankedTensorType rhsTy,
                     RankedTensorType accTy, bool useBf16x3,
                     ConversionPatternRewriter &rewriter) {
    Location loc = op.getLoc();
    auto bf16Ty = rewriter.getBF16Type();
    auto lhsBf16Ty = RankedTensorType::get(lhsTy.getShape(), bf16Ty);
    auto rhsBf16Ty = RankedTensorType::get(rhsTy.getShape(), bf16Ty);
    auto ieeeAttr = triton::InputPrecisionAttr::get(
        rewriter.getContext(), triton::InputPrecision::IEEE);

    Value aHi = arith::TruncFOp::create(rewriter, loc, lhsBf16Ty, lhs);
    Value bHi = arith::TruncFOp::create(rewriter, loc, rhsBf16Ty, rhs);
    if (!useBf16x3) {
      rewriter.replaceOpWithNewOp<triton::DotOp>(op, accTy, aHi, bHi, acc,
                                                 ieeeAttr);
      return success();
    }

    // 3xBF16 emulation (Henry et al. 2019, ~16-bit mantissa):
    //   a = aHi + aLo, b = bHi + bLo
    //   acc + aHi*bLo + aLo*bHi + aHi*bHi
    Value aHiF32 = arith::ExtFOp::create(rewriter, loc, lhsTy, aHi);
    Value aRes = arith::SubFOp::create(rewriter, loc, lhs, aHiF32);
    Value aLo = arith::TruncFOp::create(rewriter, loc, lhsBf16Ty, aRes);

    Value bHiF32 = arith::ExtFOp::create(rewriter, loc, rhsTy, bHi);
    Value bRes = arith::SubFOp::create(rewriter, loc, rhs, bHiF32);
    Value bLo = arith::TruncFOp::create(rewriter, loc, rhsBf16Ty, bRes);

    Value zero = arith::ConstantOp::create(
        rewriter, loc,
        DenseElementsAttr::get(accTy, rewriter.getF32FloatAttr(0.0f)));
    Value d0 =
        triton::DotOp::create(rewriter, loc, accTy, aHi, bLo, zero, ieeeAttr);
    Value d1 =
        triton::DotOp::create(rewriter, loc, accTy, aLo, bHi, d0, ieeeAttr);
    Value acc1 = arith::AddFOp::create(rewriter, loc, acc, d1);
    rewriter.replaceOpWithNewOp<triton::DotOp>(op, accTy, aHi, bHi, acc1,
                                               ieeeAttr);
    return success();
  }
  static LogicalResult lowerSmallKDot(cuda_tile::MmaFOp op, Value lhs,
                                      Value rhs, Value acc, int64_t m,
                                      int64_t k, int64_t n,
                                      RankedTensorType accTy,
                                      ConversionPatternRewriter &rewriter) {
    Location loc = op.getLoc();
    auto accElt = dyn_cast<FloatType>(accTy.getElementType());
    if (!accElt)
      return op.emitOpError("small-K mmaf requires a float accumulator");
    auto toAcc = [&](Value v, ArrayRef<int64_t> shape) -> Value {
      auto ty = cast<RankedTensorType>(v.getType());
      if (ty.getElementType() == accElt)
        return v;
      auto newTy = RankedTensorType::get(shape, accElt);
      if (ty.getElementTypeBitWidth() < accElt.getWidth())
        return arith::ExtFOp::create(rewriter, loc, newTy, v);
      return arith::TruncFOp::create(rewriter, loc, newTy, v);
    };
    // a: [M,K] -> [M,K,1] -> [M,K,N]; b: [K,N] -> [1,K,N] -> [M,K,N].
    Value a = toAcc(lhs, {m, k});
    Value b = toAcc(rhs, {k, n});
    Value a3 = triton::ExpandDimsOp::create(rewriter, loc, a, 2);
    Value b3 = triton::ExpandDimsOp::create(rewriter, loc, b, 0);
    auto fullTy = RankedTensorType::get({m, k, n}, accElt);
    a3 = triton::BroadcastOp::create(rewriter, loc, fullTy, a3);
    b3 = triton::BroadcastOp::create(rewriter, loc, fullTy, b3);
    Value prod = arith::MulFOp::create(rewriter, loc, a3, b3);
    Value sum;
    if (k == 1) {
      sum = triton::ReshapeOp::create(rewriter, loc,
                                      ArrayRef<int64_t>{m, n}, prod);
    } else {
      auto reduce = triton::ReduceOp::create(rewriter, loc,
                                             ValueRange{prod}, /*axis=*/1);
      Block *body = rewriter.createBlock(&reduce.getRegion(), {},
                                         {accElt, accElt}, {loc, loc});
      rewriter.setInsertionPointToEnd(body);
      Value add = arith::AddFOp::create(rewriter, loc, body->getArgument(0),
                                        body->getArgument(1));
      triton::ReduceReturnOp::create(rewriter, loc, ValueRange{add});
      rewriter.setInsertionPointAfter(reduce);
      sum = reduce.getResult()[0];
    }
    rewriter.replaceOpWithNewOp<arith::AddFOp>(op, acc, sum);
    return success();
  }
};

// Divisibility of each dynamic stride of a make_tensor_view, recorded before
// conversion (while the `assume div_by` chains are still visible) and
// carried on the tensor-view marker cast. TMA needs every non-innermost row
// pitch to be a 16-byte multiple; a dynamic stride is only TMA-safe when its
// known divisibility proves it.
static constexpr llvm::StringLiteral kDynStrideDivAttr =
    "cuda_tile_to_triton.dyn_stride_div";

static uint64_t knownDivisor(Value v) {
  uint64_t div = 1;
  for (int hops = 0; hops < 16 && v; ++hops) {
    Operation *def = v.getDefiningOp();
    if (!def)
      break;
    if (auto assume = dyn_cast<cuda_tile::AssumeOp>(def)) {
      if (auto divBy = dyn_cast<cuda_tile::DivByAttr>(
              Attribute(assume.getPredicateAttr()))) {
        if (!divBy.getEvery() && !divBy.getAlong())
          div = std::max<uint64_t>(div, divBy.getDivisor());
      }
      v = assume->getOperand(0);
      continue;
    }
    if (auto cst = dyn_cast<cuda_tile::ConstantOp>(def)) {
      if (auto dense = dyn_cast<DenseIntElementsAttr>(cst.getValue()))
        if (dense.isSplat()) {
          int64_t c = dense.getSplatValue<APInt>().getSExtValue();
          if (c != 0)
            div = std::max<uint64_t>(div, (uint64_t)std::llabs(c));
        }
      break;
    }
    break;
  }
  return div;
}

static void annotateStrideDivisibility(Operation *scope) {
  scope->walk([](cuda_tile::MakeTensorViewOp op) {
    SmallVector<int64_t> divs;
    for (Value s : op.getDynamicStrides())
      divs.push_back((int64_t)knownDivisor(s));
    op->setAttr(kDynStrideDivAttr,
                DenseI64ArrayAttr::get(op.getContext(), divs));
  });
}

struct ConvertMakeTensorView
    : public OpConversionPattern<cuda_tile::MakeTensorViewOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::MakeTensorViewOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Value> operands;
    operands.push_back(adaptor.getBase());
    operands.append(adaptor.getDynamicShape().begin(),
                    adaptor.getDynamicShape().end());
    operands.append(adaptor.getDynamicStrides().begin(),
                    adaptor.getDynamicStrides().end());
    auto marker = rewriter.replaceOpWithNewOp<UnrealizedConversionCastOp>(
        op, op.getResult().getType(), operands);
    if (Attribute divs = op->getAttr(kDynStrideDivAttr))
      marker->setAttr(kDynStrideDivAttr, divs);
    return success();
  }
};

struct ConvertMakePartitionView
    : public OpConversionPattern<cuda_tile::MakePartitionViewOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::MakePartitionViewOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<UnrealizedConversionCastOp>(
        op, op.getResult().getType(), adaptor.getTensorView());
    return success();
  }
};

// Resolves a partition-view value (produced by make_partition_view or its
// marker cast) into the marker cast of its make_tensor_view, whose operands
// are [base ptr, shape..., strides...] (all already converted).
static FailureOr<UnrealizedConversionCastOp>
resolveTensorViewCast(Value partitionView, Operation *scope) {
  auto castOp = partitionView.getDefiningOp<UnrealizedConversionCastOp>();
  if (!castOp || castOp.getNumOperands() != 1)
    return scope->emitError("POC: partition view was not produced by "
                            "make_partition_view");
  auto tviewCast =
      castOp.getOperand(0).getDefiningOp<UnrealizedConversionCastOp>();
  if (!tviewCast)
    return scope->emitError("POC: partition view must be defined from a "
                            "make_tensor_view");
  return tviewCast;
}

// True when the tensor view's base pointer derives from an int_to_ptr
// (group-gemm style descriptor tables): the pointer is only known at
// runtime, so the backend would lower descriptor accesses through a
// shared-memory tensormap built inside the kernel. Those tensormaps need
// 128B alignment the dynamic shared window does not guarantee (the static
// dot staging ends at arbitrary offsets), producing misaligned-address
// faults. List accesses therefore used plain pointer loads/stores.
// With the current Triton (device-side tensormaps live in global scratch)
// TMA works for them: group_gemm validates and its perf suite passes (96/96,
// 67 -> ~200 TFLOPS on sm_120), so plain accesses are now opt-in only
// (CT2TT_LIST_PLAIN=1) in case the old faults reappear.
static bool basePointerFromIntToPtr(UnrealizedConversionCastOp tviewCast) {
  Value base = tviewCast.getOperand(0);
  for (int hops = 0; hops < 8 && base.getDefiningOp(); ++hops) {
    Operation *def = base.getDefiningOp();
    // Both spellings: the producer may already be converted (tt.int_to_ptr)
    // when this pattern runs, or still be cuda_tile.int_to_ptr.
    if (isa<cuda_tile::IntToPtrOp>(def) || isa<tt::IntToPtrOp>(def))
      return true;
    if (auto assume = dyn_cast<cuda_tile::AssumeOp>(def)) {
      base = assume->getOperand(0);
      continue;
    }
    break;
  }
  return false;
}

// Creates a `tt.make_tensor_desc` for the tensor view marker cast `tviewCast`
// (block shape = tile shape of the partition view being loaded/stored) at the
// marker's position.
// Expands the tensor-view marker cast into per-dimension shape (i32) and
// stride (i64) values: dynamic entries come from the cast operands, static
// ones become constants.
static FailureOr<std::pair<SmallVector<Value>, SmallVector<Value>>>
expandViewShapeStrides(ConversionPatternRewriter &rewriter,
                       UnrealizedConversionCastOp tviewCast) {
  auto tensorViewTy =
      cast<cuda_tile::TensorViewType>(tviewCast.getResult(0).getType());
  unsigned rank = tensorViewTy.getShape().size();
  unsigned numDynShape = 0, numDynStride = 0;
  for (int64_t d : tensorViewTy.getShape())
    if (d == cuda_tile::TensorViewType::kDynamic)
      numDynShape++;
  for (int64_t s : tensorViewTy.getStrides())
    if (s == cuda_tile::TensorViewType::kDynamic)
      numDynStride++;
  if (tviewCast.getNumOperands() != 1 + numDynShape + numDynStride)
    return tviewCast.emitError("POC: unexpected tensor view operand count");

  Location loc = tviewCast.getLoc();
  unsigned nextOperand = 1;
  SmallVector<Value> shapes, strides;
  for (unsigned i = 0; i < rank; ++i) {
    int64_t dim = tensorViewTy.getShape()[i];
    if (dim == cuda_tile::TensorViewType::kDynamic) {
      shapes.push_back(tviewCast.getOperand(nextOperand++));
    } else {
      shapes.push_back(arith::ConstantOp::create(
          rewriter, loc, rewriter.getIntegerType(32),
          rewriter.getIntegerAttr(rewriter.getIntegerType(32), dim)));
    }
  }
  for (unsigned i = 0; i < rank; ++i) {
    int64_t stride = tensorViewTy.getStrides()[i];
    if (stride == cuda_tile::TensorViewType::kDynamic) {
      // Widen dynamic strides to i64 (the tt.make_tensor_desc / address
      // math contract).
      strides.push_back(arith::ExtSIOp::create(
                            rewriter, loc, rewriter.getIntegerType(64),
                            tviewCast.getOperand(nextOperand++))
                            .getResult());
    } else {
      strides.push_back(arith::ConstantOp::create(
          rewriter, loc, rewriter.getIntegerType(64),
          rewriter.getIntegerAttr(rewriter.getIntegerType(64), stride)));
    }
  }
  return std::make_pair(std::move(shapes), std::move(strides));
}

// Builds the address tensor and mask for a plain masked load/store that
// replaces a descriptor access: the block tile `blockShape` at tile
// coordinates `coords` of the view described by `tviewCast`.
static FailureOr<std::pair<Value, Value>>
buildPlainAddressAndMask(ConversionPatternRewriter &rewriter,
                         UnrealizedConversionCastOp tviewCast,
                         ValueRange coords, ArrayRef<int64_t> blockShape,
                         ArrayRef<int32_t> dimMap, Type elemType) {
  Location loc = tviewCast.getLoc();
  auto shapeStrides = expandViewShapeStrides(rewriter, tviewCast);
  if (failed(shapeStrides))
    return failure();
  auto shapeStridesVal = *shapeStrides;
  SmallVector<Value> viewShapes = std::move(shapeStridesVal.first);
  SmallVector<Value> viewStrides = std::move(shapeStridesVal.second);
  unsigned rank = blockShape.size();
  if (coords.size() != rank)
    return tviewCast.emitError("POC: index count does not match rank");
  // dim_map: tile dim i corresponds to tensor view dim dimMap[i] (identity
  // when absent). All per-dim lookups below go through it.
  SmallVector<int32_t> dimMapV(dimMap.begin(), dimMap.end());
  if (dimMapV.empty())
    for (unsigned i = 0; i < rank; ++i)
      dimMapV.push_back((int32_t)i);
  if (dimMapV.size() != rank)
    return tviewCast.emitError("POC: dim_map size does not match rank");
  auto shapeOf = [&](unsigned tileDim) -> Value {
    return viewShapes[dimMapV[tileDim]];
  };
  auto strideOf = [&](unsigned tileDim) -> Value {
    return viewStrides[dimMapV[tileDim]];
  };
  Value ptr = tviewCast.getOperand(0);
  if (!isa<triton::PointerType>(ptr.getType()))
    return tviewCast.emitError("POC: descriptor base pointer was not "
                               "converted to a Triton pointer");

  auto blockTy = RankedTensorType::get(blockShape, elemType);
  auto i1BlockTy = RankedTensorType::get(blockShape, rewriter.getI1Type());
  auto i64BlockTy = RankedTensorType::get(blockShape, rewriter.getIntegerType(64));

  // Scalar part: dims with a single element contribute a constant offset to
  // the base pointer.
  for (unsigned d = 0; d < rank; ++d) {
    if (blockShape[d] != 1)
      continue;
    auto coordTy = dyn_cast<IntegerType>(coords[d].getType());
    if (!coordTy)
      return tviewCast.emitError("POC: indices must be scalar integers");
    auto coord64 =
        arith::ExtSIOp::create(rewriter, loc, rewriter.getIntegerType(64),
                               coords[d]);
    auto scaled = arith::MulIOp::create(rewriter, loc, coord64, strideOf(d));
    ptr = triton::AddPtrOp::create(rewriter, loc, ptr.getType(), ptr,
                                   scaled.getResult());
  }

  // Tensor part: per-dim element indices and bounds masks, broadcast to the
  // block shape.
  Value mask;
  Value linearOffset;
  for (unsigned d = 0; d < rank; ++d) {
    if (blockShape[d] == 1) {
      // Mask contribution for unit blocks: coord < shape[dim].
      auto inBounds = arith::CmpIOp::create(
          rewriter, loc, arith::CmpIPredicate::slt, coords[d], shapeOf(d));
      Value maskFull = triton::SplatOp::create(rewriter, loc, i1BlockTy,
                                               inBounds.getResult());
      mask = mask ? arith::AndIOp::create(rewriter, loc, mask, maskFull).getResult()
                  : maskFull;
      continue;
    }
    // idx = coord * blockSize + arange(0, blockSize), as a 1-d i32 tensor.
    auto coordTy = dyn_cast<IntegerType>(coords[d].getType());
    if (!coordTy)
      return tviewCast.emitError("POC: indices must be scalar integers");
    auto scaledCoord = arith::MulIOp::create(
        rewriter, loc, coords[d],
        arith::ConstantOp::create(rewriter, loc, coords[d].getType(),
                                  rewriter.getIntegerAttr(coordTy,
                                                          blockShape[d])));
    auto rangeTy = RankedTensorType::get({blockShape[d]}, coordTy);
    auto range = triton::MakeRangeOp::create(rewriter, loc, rangeTy,
                                             /*start=*/0, /*end=*/blockShape[d]);
    auto idx = arith::AddIOp::create(
        rewriter, loc, range,
        triton::SplatOp::create(rewriter, loc, rangeTy, scaledCoord.getResult()));

    // The reshapes below only insert unit dims ([n] -> [1, .., n, .., 1]).
    // They must not allow element reordering: these tensors become addresses
    // and masks, and a reordered layout desynchronizes elements from their
    // threads -- latent until Triton can vectorize the access (with argument
    // divisibility known, MHC's apply_residual issued 16-byte loads at 2-byte
    // strides: misaligned address).
    // Mask: idx < shape[dim], broadcast to the block shape.
    auto shapeSplat = triton::SplatOp::create(rewriter, loc, rangeTy,
                                              shapeOf(d));
    auto mask1D = arith::CmpIOp::create(
        rewriter, loc, rangeTy.clone(rewriter.getI1Type()),
        arith::CmpIPredicate::slt, idx, shapeSplat);
    SmallVector<int64_t> midShape(rank, 1);
    midShape[d] = blockShape[d];
    auto maskMid = tt::ReshapeOp::create(
        rewriter, loc, RankedTensorType::get(midShape, rewriter.getI1Type()),
        mask1D, /*allowReorder=*/false);
    auto maskFull = tt::BroadcastOp::create(rewriter, loc, i1BlockTy, maskMid);
    mask = mask ? arith::AndIOp::create(rewriter, loc, mask, maskFull).getResult()
                : maskFull.getResult();

    // Offset contribution: idx * stride, broadcast to the block shape.
    auto idx64 = arith::ExtSIOp::create(
        rewriter, loc, rangeTy.clone(rewriter.getIntegerType(64)), idx);
    auto strideSplat = triton::SplatOp::create(
        rewriter, loc, rangeTy.clone(rewriter.getIntegerType(64)), strideOf(d));
    auto off1D = arith::MulIOp::create(rewriter, loc, idx64, strideSplat);
    auto offMid = tt::ReshapeOp::create(
        rewriter, loc,
        RankedTensorType::get(midShape, rewriter.getIntegerType(64)), off1D,
        /*allowReorder=*/false);
    auto offFull = tt::BroadcastOp::create(rewriter, loc, i64BlockTy, offMid);
    linearOffset =
        linearOffset
            ? arith::AddIOp::create(rewriter, loc, linearOffset, offFull)
                  .getResult()
            : offFull.getResult();
  }
  if (!linearOffset)
    linearOffset = arith::ConstantOp::create(
        rewriter, loc, i64BlockTy,
        DenseElementsAttr::get(i64BlockTy, rewriter.getI64IntegerAttr(0)));

  auto ptrTensorTy = RankedTensorType::get(blockShape, ptr.getType());
  auto ptrTensor = triton::AddPtrOp::create(
      rewriter, loc, ptrTensorTy,
      triton::SplatOp::create(rewriter, loc, ptrTensorTy, ptr), linearOffset);
  return std::make_pair(ptrTensor.getResult(), mask);
}

static FailureOr<Value>
buildDescriptor(ConversionPatternRewriter &rewriter,
                UnrealizedConversionCastOp tviewCast,
                ArrayRef<int64_t> blockShape,
                DenseMap<Operation *, Value> &descCache) {
  Location loc = tviewCast.getLoc();
  // One descriptor per distinct tensor view: partition views over the same
  // tensor view share it (the original kernel created it once, too). Check
  // before building anything so cache hits leave no dead code behind.
  // The cache is keyed by tensor view only: reuse an entry only when its
  // block shape matches (a view loaded both transposed and not needs two).
  auto cached = descCache.find(tviewCast);
  if (cached != descCache.end()) {
    auto cachedTy = cast<triton::TensorDescType>(cached->second.getType());
    if (cachedTy.getBlockType().getShape() == blockShape)
      return cached->second;
  }
  // Everything the descriptor needs is created at the tensor-view marker's
  // position so the descriptor is not re-created inside loops (the marker is
  // outside any loop by construction and its operands dominate it).
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(tviewCast);

  auto tensorViewTy =
      cast<cuda_tile::TensorViewType>(tviewCast.getResult(0).getType());
  Type elemType = tensorViewTy.getElementType();

  Value ptr = tviewCast.getOperand(0);
  if (!isa<triton::PointerType>(ptr.getType()))
    return tviewCast.emitError("POC: descriptor base pointer was not "
                               "converted to a Triton pointer");

  // The marker cast carries [ptr, dynamic shape..., dynamic strides...];
  // static entries of the tensor view type become constants here.
  unsigned rank = blockShape.size();
  unsigned numDynShape = 0, numDynStride = 0;
  for (int64_t d : tensorViewTy.getShape())
    if (d == cuda_tile::TensorViewType::kDynamic)
      numDynShape++;
  for (int64_t s : tensorViewTy.getStrides())
    if (s == cuda_tile::TensorViewType::kDynamic)
      numDynStride++;
  if (tviewCast.getNumOperands() != 1 + numDynShape + numDynStride)
    return tviewCast.emitError("POC: unexpected tensor view operand count");

  // Shapes stay i32, strides widen to i64 (tt.make_tensor_desc contract).
  auto widen = [&](Value v) -> FailureOr<Value> {
    auto intTy = dyn_cast<IntegerType>(v.getType());
    if (!intTy)
      return tviewCast.emitError("POC: descriptor shape/stride value is not "
                                 "an integer");
    if (intTy.getWidth() < 64)
      return arith::ExtSIOp::create(rewriter, loc, rewriter.getIntegerType(64),
                                    v)
          .getResult();
    return v;
  };

  unsigned nextOperand = 1;
  SmallVector<Value> shape;
  for (unsigned i = 0; i < rank; ++i) {
    int64_t dim = tensorViewTy.getShape()[i];
    if (dim != cuda_tile::TensorViewType::kDynamic) {
      shape.push_back(arith::ConstantOp::create(
          rewriter, loc, rewriter.getIntegerType(32),
          rewriter.getIntegerAttr(rewriter.getIntegerType(32), dim)));
      continue;
    }
    Value v = tviewCast.getOperand(nextOperand++);
    if (!isa<IntegerType>(v.getType()) ||
        cast<IntegerType>(v.getType()).getWidth() > 32)
      return tviewCast.emitError("POC: descriptor shape must be i32");
    shape.push_back(v);
  }
  SmallVector<Value> strides;
  for (unsigned i = 0; i < rank; ++i) {
    int64_t stride = tensorViewTy.getStrides()[i];
    if (stride != cuda_tile::TensorViewType::kDynamic) {
      strides.push_back(arith::ConstantOp::create(
          rewriter, loc, rewriter.getIntegerType(64),
          rewriter.getIntegerAttr(rewriter.getIntegerType(64), stride)));
      continue;
    }
    auto r = widen(tviewCast.getOperand(nextOperand++));
    if (failed(r))
      return failure();
    strides.push_back(*r);
  }

  auto descType = triton::TensorDescType::get(
      llvm::SmallVector<int64_t>(blockShape), elemType, Attribute());
  auto desc = triton::MakeTensorDescOp::create(
      rewriter, loc, ptr, shape, strides,
      llvm::SmallVector<int32_t>(blockShape.begin(), blockShape.end()),
      /*isSignedInteger=*/false, triton::PaddingOption::PAD_ZERO);
  descCache[tviewCast] = desc.getResult();
  return desc.getResult();
}

// View coordinates are tile indices; Triton descriptor offsets are element
// offsets (the forward pass divides by the tile size).
static FailureOr<SmallVector<Value>>
descriptorOffsets(ConversionPatternRewriter &rewriter, Operation *op,
                  ValueRange indices, ArrayRef<int64_t> blockShape) {
  if (indices.size() != blockShape.size())
    return op->emitOpError("POC: index count does not match rank");
  SmallVector<Value> offsets;
  for (auto [i, coord] : llvm::enumerate(indices)) {
    auto coordTy = dyn_cast<IntegerType>(coord.getType());
    if (!coordTy)
      return op->emitOpError("POC: indices must be scalar integers");
    if (blockShape[i] == 1) {
      offsets.push_back(coord);
      continue;
    }
    auto tileConst = arith::ConstantOp::create(
        rewriter, op->getLoc(), coord.getType(),
        rewriter.getIntegerAttr(coordTy, blockShape[i]));
    offsets.push_back(
        arith::MulIOp::create(rewriter, op->getLoc(), coord, tileConst));
  }
  return offsets;
}

// True if the op is nested inside a loop: TMA descriptor copies are only
// worth their setup/waits there, where the software pipeliner can overlap
// them. Loop-free accesses are faster as plain masked loads.
static bool isInsideLoop(Operation *op) {
  for (Operation *parent = op->getParentOp(); parent;
       parent = parent->getParentOp())
    if (isa<scf::ForOp, cuda_tile::ForOp>(parent))
      return true;
  return false;
}

// Shared-memory bytes stock Triton needs to stage this view access's tile
// for TMA (numElements * elementSize).
static int64_t tileByteSize(cuda_tile::TileType tileTy) {
  int64_t numElements = 1;
  for (int64_t d : tileTy.getShape())
    numElements *= d;
  return numElements * (tileTy.getElementType().getIntOrFloatBitWidth() / 8);
}

// TMA's innermost box dimension transfers at 16-byte granularity; a smaller
// block (e.g. a 2xf32 rstd store) builds an invalid tensormap that faults
// with an illegal instruction at runtime.
// A non-identity dim_map is a transposed fragment: its innermost tile dim
// is not memory-contiguous, which no TMA descriptor can express.
static bool isIdentityDimMap(::llvm::ArrayRef<int32_t> dimMap) {
  for (auto [i, v] : llvm::enumerate(dimMap))
    if (v != (int32_t)i)
      return false;
  return true;
}

// Tile shape in memory order: tile dim i maps to tensor-view dim dimMap[i].
static SmallVector<int64_t> memoryOrderShape(ArrayRef<int64_t> tileShape,
                                             ArrayRef<int32_t> dimMap) {
  SmallVector<int64_t> mem(tileShape.begin(), tileShape.end());
  if (dimMap.size() == tileShape.size())
    for (auto [i, m] : llvm::enumerate(dimMap))
      mem[m] = tileShape[i];
  return mem;
}

static constexpr int64_t kMinTmaTileBytes = 16;

// Below this size a TMA access costs more than it saves: each one goes
// through an mbarrier expect/wait, which dominates latency-bound loops over
// tiny tiles (recurrent gated delta rule loads 256 B q/k and 16 B v tiles per
// time step: 3.85 ms with TMA vs 1.38 ms plain at T=2048; cuTile 1.67 ms).
// Matmul/attention operand tiles are >= 4 KiB and keep TMA. Applies in every
// load mode; CT2TT_MIN_TMA_BYTES overrides (0 disables).
static int64_t minUsefulTmaTileBytes() {
  static const int64_t bytes = [] {
    if (const char *env = getenv("CT2TT_MIN_TMA_BYTES"))
      return (int64_t)std::strtoll(env, nullptr, 10);
    return (int64_t)1024;
  }();
  return bytes;
}
static bool tmaFits(cuda_tile::TileType tileTy, int64_t maxTmaTileBytes) {
  int64_t bytes = tileByteSize(tileTy);
  return bytes >= kMinTmaTileBytes && bytes <= maxTmaTileBytes;
}

// TMA layout constraints beyond plain tile size: the tile must fit inside
// the tensor (group-gemm descriptor tables read a 1x8 tile from a ?x5xi64
// view) and every row pitch must be a 16-byte multiple (a 5-wide i64 table
// has a 40B pitch). Violating views lower to plain pointer accesses: their
// tensormap would be invalid, and the shared-memory tensormap construction
// additionally relies on a 128-byte alignment of the dynamic shared window
// that stock Triton does not guarantee.
static bool tmaLayoutValid(UnrealizedConversionCastOp tviewCast,
                           cuda_tile::TileType tileTy) {
  auto tensorViewTy =
      cast<cuda_tile::TensorViewType>(tviewCast.getResult(0).getType());
  Type elemType = tensorViewTy.getElementType();
  if (!isa<IntegerType, FloatType>(elemType))
    return true;
  int64_t elemBytes = elemType.getIntOrFloatBitWidth() / 8;
  ArrayRef<int64_t> shape = tensorViewTy.getShape();
  ArrayRef<int64_t> strides = tensorViewTy.getStrides();
  ArrayRef<int64_t> tile = tileTy.getShape();
  auto dynDivs = tviewCast->getAttrOfType<DenseI64ArrayAttr>(kDynStrideDivAttr);
  unsigned dynIdx = 0;
  for (unsigned i = 0; i < shape.size(); ++i) {
    if (shape[i] != cuda_tile::TensorViewType::kDynamic &&
        tile[i] > shape[i])
      return false;
    bool dynStride = i < strides.size() &&
                     strides[i] == cuda_tile::TensorViewType::kDynamic;
    if (i + 1 < strides.size()) {
      if (!dynStride && (strides[i] * elemBytes) % 16 != 0)
        return false;
      // A dynamic row pitch must be provably 16-byte aligned (e.g. K=511
      // f16 rows have a 1022-byte pitch: cuTile then emits no div_by and a
      // descriptor would read misaligned rows). Without the annotation
      // (unexpected), keep the previous permissive behavior.
      if (dynStride && dynDivs && dynIdx < dynDivs.size() &&
          (dynDivs[dynIdx] * elemBytes) % 16 != 0)
        return false;
    }
    if (dynStride)
      dynIdx++;
  }
  if (!strides.empty() &&
      strides.back() != cuda_tile::TensorViewType::kDynamic &&
      strides.back() != 1)
    return false;
  // The innermost box dimension itself must span at least 16 bytes: a
  // (64, 1) f32 tile is 256 bytes in total but only 4 bytes wide, which
  // builds an invalid tensormap (illegal instruction at runtime).
  if (!tile.empty() && tile.back() * elemBytes < kMinTmaTileBytes)
    return false;
  return true;
}

struct ConvertLoadViewTko
    : public OpConversionPattern<cuda_tile::LoadViewTkoOp> {
  // Cache of already-created descriptors, keyed by the tensor-view marker.
  DenseMap<Operation *, Value> &descCache;
  bool plainLoads;
  bool autoPlainLoads;
  int64_t maxTmaTileBytes;
  ConvertLoadViewTko(const TypeConverter &typeConverter, MLIRContext *context,
                     DenseMap<Operation *, Value> &cache, bool plainLoads,
                     bool autoPlainLoads, int64_t maxTmaTileBytes)
      : OpConversionPattern(typeConverter, context), descCache(cache),
        plainLoads(plainLoads), autoPlainLoads(autoPlainLoads),
        maxTmaTileBytes(maxTmaTileBytes) {}

  LogicalResult
  matchAndRewrite(cuda_tile::LoadViewTkoOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op.getResultToken().use_empty())
      return op.emitOpError("POC: used token results are not supported");
    bool usePlain = plainLoads || (autoPlainLoads && !isInsideLoop(op.getOperation()));
    auto pviewTy =
        dyn_cast<cuda_tile::PartitionViewType>(op.getView().getType());
    if (!pviewTy)
      return op.emitOpError("POC: load_view_tko is only supported on "
                            "partition views");
    auto tvc = resolveTensorViewCast(adaptor.getView(), op);
    if (succeeded(static_cast<LogicalResult>(tvc))) {
      cuda_tile::TileType tileTy;
      if (auto tileShape = pviewTy.getTileShape()) {
        // TMA constraints apply to the tile in *memory* order: with a
        // transposing dim_map the descriptor block is the permuted shape.
        SmallVector<int64_t> tileDims(tileShape.asArrayRef().begin(),
                                      tileShape.asArrayRef().end());
        SmallVector<int64_t> dims =
            memoryOrderShape(tileDims, pviewTy.getDimMap());
        tileTy = cuda_tile::TileType::get(
            dims,
            cast<cuda_tile::TensorViewType>(tvc->getResult(0).getType())
                .getElementType());
      }
      if (tileTy && ((basePointerFromIntToPtr(*tvc) && getenv("CT2TT_LIST_PLAIN")) ||
                     !tmaLayoutValid(*tvc, tileTy)))
        usePlain = true;
    }
    // Huge tiles do not fit in shared memory for TMA staging; sub-16-byte
    // tiles are below the TMA minimum transfer size (invalid tensormap);
    // non-zero padding has no descriptor equivalent (plain 'other').
    bool negInfPadding = pviewTy.getPaddingValue() &&
                         pviewTy.getPaddingValue().getValue() ==
                             cuda_tile::PaddingValue::neg_inf;
    if (negInfPadding)
      usePlain = true;
    // A non-identity dim_map is a transposed fragment. It is loaded through
    // a descriptor in memory order and transposed with tt.trans (the cuTile
    // spec defines it as exactly that); before, it fell back to plain masked
    // loads, which Triton cannot vectorize when the bounds are runtime values
    // (FMHA's K^T: 2-byte loads, no pipelining). CT2TT_TRANSPOSED_PLAIN=1
    // restores the plain path.
    if (!isIdentityDimMap(pviewTy.getDimMap()) &&
        getenv("CT2TT_TRANSPOSED_PLAIN"))
      usePlain = true;
    if (auto tileTy = dyn_cast<cuda_tile::TileType>(op.getTile().getType()))
      if ((autoPlainLoads && !tmaFits(tileTy, maxTmaTileBytes)) ||
          tileByteSize(tileTy) < minUsefulTmaTileBytes())
        usePlain = true;
    if (pviewTy.getPaddingValue() &&
        pviewTy.getPaddingValue().getValue() != cuda_tile::PaddingValue::zero &&
        pviewTy.getPaddingValue().getValue() != cuda_tile::PaddingValue::neg_inf)
      return op.emitOpError("POC: only zero/neg-inf padding views are "
                            "supported (plain loads use the padding as "
                            "'other'; descriptors pad with zero)");
    auto tviewCast = resolveTensorViewCast(adaptor.getView(), op);
    if (failed(tviewCast))
      return failure();

    SmallVector<int64_t> blockShape(pviewTy.getTileShape().asArrayRef().begin(),
                                    pviewTy.getTileShape().asArrayRef().end());
    Type newResultType = getTypeConverter()->convertType(op.getTile().getType());
    auto elemType =
        cast<RankedTensorType>(newResultType).getElementType();

    if (usePlain) {
      auto address = buildPlainAddressAndMask(
          rewriter, *tviewCast, adaptor.getIndex(), blockShape,
          pviewTy.getDimMap(), elemType);
      if (failed(address))
        return failure();
      // The view's padding value becomes the `other` operand (neg_inf is
      // the softmax idiom; zero is the default).
      TypedAttr otherAttr =
          (pviewTy.getPaddingValue() &&
           pviewTy.getPaddingValue().getValue() ==
               cuda_tile::PaddingValue::neg_inf)
              ? FloatAttr::get(elemType, -std::numeric_limits<double>::infinity())
              : rewriter.getZeroAttr(elemType);
      auto otherScalar =
          arith::ConstantOp::create(rewriter, op.getLoc(), elemType, otherAttr);
      auto otherSplat = triton::SplatOp::create(
          rewriter, op.getLoc(),
          RankedTensorType::get(blockShape, elemType), otherScalar);
      auto load = triton::LoadOp::create(rewriter, op.getLoc(), newResultType,
                                         address->first, address->second,
                                         otherSplat, Attribute(),
                                         /*isVolatile=*/false);
      rewriter.replaceOpWithMultiple(op, {{load.getResult()}, {}});
      return success();
    }
    // Descriptor path requires zero padding (Triton descriptors).
    if (pviewTy.getPaddingValue() &&
        pviewTy.getPaddingValue().getValue() != cuda_tile::PaddingValue::zero)
      return op.emitOpError("POC: descriptor loads only support zero "
                            "padding; use plain-loads for this view");

    // Transposing dim_map: block shape and indices in memory order, then
    // tt.trans back to the tile order (order = dim_map: tile dim i is memory
    // dim dim_map[i]).
    ArrayRef<int32_t> dimMap = pviewTy.getDimMap();
    bool transposed = !isIdentityDimMap(dimMap);
    SmallVector<int64_t> memBlock = memoryOrderShape(blockShape, dimMap);
    SmallVector<Value> memIndex(adaptor.getIndex().begin(),
                                adaptor.getIndex().end());
    if (transposed)
      for (auto [i, m] : llvm::enumerate(dimMap))
        memIndex[m] = adaptor.getIndex()[i];

    auto desc = buildDescriptor(rewriter, *tviewCast, memBlock, descCache);
    if (failed(desc))
      return failure();

    auto offsets = descriptorOffsets(rewriter, op, memIndex, memBlock);
    if (failed(offsets))
      return failure();

    Type loadType = transposed ? RankedTensorType::get(memBlock, elemType)
                               : newResultType;
    Value loaded = triton::DescriptorLoadOp::create(
        rewriter, op.getLoc(), loadType, *desc, *offsets, Attribute());
    if (transposed)
      loaded = triton::TransOp::create(
          rewriter, op.getLoc(), newResultType, loaded,
          rewriter.getDenseI32ArrayAttr(dimMap));
    rewriter.replaceOpWithMultiple(op, {{loaded}, {}});
    return success();
  }
};

// Atomic reduction of a tile into a partition view (e.g. mamba2 backward's
// split-chunk gradient accumulation): the tile's addresses and bounds mask
// come from the plain-access builder (dim_map honored), and every element is
// reduced with tt.atomic_rmw (same mode, ordering and scope). The old values
// are not returned by the cuTile op, so the result is dropped.
struct ConvertAtomicRedViewTko
    : public OpConversionPattern<cuda_tile::AtomicRedViewTkoOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::AtomicRedViewTkoOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op.getResultToken().use_empty())
      return op.emitOpError("POC: used token results are not supported");
    auto pviewTy =
        dyn_cast<cuda_tile::PartitionViewType>(op.getView().getType());
    if (!pviewTy || !pviewTy.getTileShape())
      return op.emitOpError("POC: atomic_red_view_tko is only supported on "
                            "partition views");
    auto tviewCast = resolveTensorViewCast(adaptor.getView(), op);
    if (failed(tviewCast))
      return failure();
    SmallVector<int64_t> blockShape(pviewTy.getTileShape().asArrayRef().begin(),
                                    pviewTy.getTileShape().asArrayRef().end());
    auto valueTy = cast<RankedTensorType>(adaptor.getValue().getType());
    auto address = buildPlainAddressAndMask(
        rewriter, *tviewCast, adaptor.getIndex(), blockShape,
        pviewTy.getDimMap(), valueTy.getElementType());
    if (failed(address))
      return failure();
    triton::AtomicRMWOp::create(
        rewriter, op.getLoc(), valueTy,
        convertAtomicRmwModeToTriton(op.getMode()), address->first,
        adaptor.getValue(), address->second,
        convertAtomicRmwSemToTriton(op.getMemoryOrderingSemantics()),
        convertAtomicRmwScopeToTriton(op.getMemoryScope()));
    rewriter.replaceOpWithMultiple(op, {{}});
    return success();
  }
};

struct ConvertStoreViewTko
    : public OpConversionPattern<cuda_tile::StoreViewTkoOp> {
  DenseMap<Operation *, Value> &descCache;
  bool plainLoads;
  bool autoPlainLoads;
  int64_t maxTmaTileBytes;
  ConvertStoreViewTko(const TypeConverter &typeConverter, MLIRContext *context,
                      DenseMap<Operation *, Value> &cache, bool plainLoads,
                      bool autoPlainLoads, int64_t maxTmaTileBytes)
      : OpConversionPattern(typeConverter, context), descCache(cache),
        plainLoads(plainLoads), autoPlainLoads(autoPlainLoads),
        maxTmaTileBytes(maxTmaTileBytes) {}

  LogicalResult
  matchAndRewrite(cuda_tile::StoreViewTkoOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op.getResultToken().use_empty())
      return op.emitOpError("POC: used token results are not supported");
    bool usePlain = plainLoads || (autoPlainLoads && !isInsideLoop(op.getOperation()));
    auto pviewTy =
        dyn_cast<cuda_tile::PartitionViewType>(op.getView().getType());
    if (!pviewTy)
      return op.emitOpError("POC: store_view_tko is only supported on "
                            "partition views");
    auto tvc = resolveTensorViewCast(adaptor.getView(), op);
    if (succeeded(static_cast<LogicalResult>(tvc))) {
      cuda_tile::TileType tileTy;
      if (auto tileShape = pviewTy.getTileShape()) {
        SmallVector<int64_t> dims(tileShape.asArrayRef());
        tileTy = cuda_tile::TileType::get(
            dims,
            cast<cuda_tile::TensorViewType>(tvc->getResult(0).getType())
                .getElementType());
      }
      if (tileTy && ((basePointerFromIntToPtr(*tvc) && getenv("CT2TT_LIST_PLAIN")) ||
                     !tmaLayoutValid(*tvc, tileTy)))
        usePlain = true;
    }
    if (auto tileTy = dyn_cast<cuda_tile::TileType>(op.getTile().getType()))
      if ((autoPlainLoads && !tmaFits(tileTy, maxTmaTileBytes)) ||
          tileByteSize(tileTy) < minUsefulTmaTileBytes())
        usePlain = true;
    if (!isIdentityDimMap(pviewTy.getDimMap()))
      usePlain = true;
    auto tviewCast = resolveTensorViewCast(adaptor.getView(), op);
    if (failed(tviewCast))
      return failure();

    SmallVector<int64_t> blockShape(pviewTy.getTileShape().asArrayRef().begin(),
                                    pviewTy.getTileShape().asArrayRef().end());

    if (usePlain) {
      auto elemType =
          cast<RankedTensorType>(adaptor.getTile().getType()).getElementType();
      auto address = buildPlainAddressAndMask(
          rewriter, *tviewCast, adaptor.getIndex(), blockShape,
          pviewTy.getDimMap(), elemType);
      if (failed(address))
        return failure();
      triton::StoreOp::create(rewriter, op.getLoc(), address->first,
                              adaptor.getTile(), address->second);
      rewriter.replaceOpWithMultiple(op, {{}});
      return success();
    }

    auto desc = buildDescriptor(rewriter, *tviewCast, blockShape, descCache);
    if (failed(desc))
      return failure();

    auto offsets =
        descriptorOffsets(rewriter, op, adaptor.getIndex(), blockShape);
    if (failed(offsets))
      return failure();

    triton::DescriptorStoreOp::create(rewriter, op.getLoc(), *desc,
                                      adaptor.getTile(), *offsets);
    rewriter.replaceOpWithMultiple(op, {{}});
    return success();
  }
};

// get_index_space_shape of a partition view returns, per dimension, the
// number of tiles: ceil(shape[dim] / tile[dim]) — the same value stock
// Triton computes with the `tl.cdiv` idiom.
struct ConvertGetIndexSpaceShape
    : public OpConversionPattern<cuda_tile::GetIndexSpaceShapeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::GetIndexSpaceShapeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto pviewTy =
        dyn_cast<cuda_tile::PartitionViewType>(op.getSrc().getType());
    if (!pviewTy)
      return op.emitOpError("POC: get_index_space_shape is only supported "
                            "on partition views");
    auto tviewCast = resolveTensorViewCast(adaptor.getSrc(), op);
    if (failed(tviewCast))
      return failure();
    auto tileShape = pviewTy.getTileShape();
    SmallVector<int64_t> tiles(tileShape.asArrayRef().begin(),
                               tileShape.asArrayRef().end());
    auto tensorViewTy = cast<cuda_tile::TensorViewType>(
        (*tviewCast)->getResult(0).getType());

    SmallVector<Value> results;
    unsigned nextOperand = 1;
    for (auto [dim, tileSize] : llvm::enumerate(tiles)) {
      int64_t dimSize = tensorViewTy.getShape()[dim];
      Value shapeVal;
      if (dimSize != cuda_tile::TensorViewType::kDynamic) {
        shapeVal = arith::ConstantOp::create(
            rewriter, op.getLoc(), rewriter.getIntegerType(32),
            rewriter.getIntegerAttr(rewriter.getIntegerType(32), dimSize));
      } else {
        shapeVal = (*tviewCast)->getOperand(nextOperand++);
        if (!isa<IntegerType>(shapeVal.getType()))
          return op.emitOpError("POC: failed to convert the view shape value");
      }
      if (tileSize == 1) {
        results.push_back(shapeVal);
        continue;
      }
      // cdiv idiom: (shape + (tile - 1)) / tile.
      auto tileConst = arith::ConstantOp::create(
          rewriter, op.getLoc(), shapeVal.getType(),
          rewriter.getIntegerAttr(cast<IntegerType>(shapeVal.getType()),
                                  tileSize));
      auto one = arith::ConstantOp::create(
          rewriter, op.getLoc(), shapeVal.getType(),
          rewriter.getIntegerAttr(cast<IntegerType>(shapeVal.getType()), 1));
      auto tileM1 = arith::SubIOp::create(rewriter, op.getLoc(),
                                          tileConst.getResult(), one.getResult());
      auto sum = arith::AddIOp::create(rewriter, op.getLoc(), shapeVal,
                                       tileM1.getResult());
      results.push_back(arith::DivSIOp::create(rewriter, op.getLoc(),
                                               sum.getResult(),
                                               tileConst.getResult()));
    }
    SmallVector<SmallVector<Value>> repls = llvm::map_to_vector(
        results, [](Value v) { return SmallVector<Value>{v}; });
    rewriter.replaceOpWithMultiple(op, repls);
    return success();
  }
};


//===--- Region control flow (if/else) and layout ops ---===//

// if/else with results: the regions are spliced as-is; the `yield`
// terminators inside become scf.yield via the parent-aware ConvertYield,
// and their body ops are converted by the driver like any other region.
struct ConvertIf : public OpConversionPattern<cuda_tile::IfOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::IfOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (op->getNumResults() == 1 &&
        isa<cuda_tile::TokenType>(op.getResult(0).getType()))
      return op.emitOpError("POC: token-only if results are not supported");
    SmallVector<Type> resultTypes;
    if (failed(getTypeConverter()->convertTypes(op->getResultTypes(),
                                                resultTypes)))
      return failure();
    auto newIf = scf::IfOp::create(rewriter, op.getLoc(), resultTypes,
                                   adaptor.getCondition(),
                                   /*hasElse=*/
                                   op->getNumRegions() > 1);
    for (auto [oldRegion, newRegion] :
         llvm::zip(op->getRegions(), newIf->getRegions())) {
      // scf.if pre-creates its region blocks (with the implicit terminator);
      // erase the placeholder before splicing the original block in.
      rewriter.eraseBlock(&newRegion.front());
      rewriter.inlineRegionBefore(oldRegion, newRegion, newRegion.end());
    }
    rewriter.replaceOp(op, newIf.getResults());
    return success();
  }
};

struct ConvertPermute : public OpConversionPattern<cuda_tile::PermuteOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::PermuteOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    // Same semantics: result dim j = source dim permutation[j].
    rewriter.replaceOpWithNewOp<triton::TransOp>(
        op, newResultType, adaptor.getSource(),
        rewriter.getDenseI32ArrayAttr(op.getPermutation()));
    return success();
  }
};

struct ConvertLog2 : public OpConversionPattern<cuda_tile::Log2Op> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::Log2Op op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<math::Log2Op>(op, newResultType,
                                              adaptor.getSource());
    return success();
  }
};

struct ConvertAbsF : public OpConversionPattern<cuda_tile::AbsFOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::AbsFOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<math::AbsFOp>(op, newResultType,
                                              adaptor.getSource());
    return success();
  }
};

struct ConvertTanH : public OpConversionPattern<cuda_tile::TanHOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::TanHOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<math::TanhOp>(op, newResultType,
                                              adaptor.getSource());
    return success();
  }
};

struct ConvertLog : public OpConversionPattern<cuda_tile::LogOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::LogOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type newResultType = getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<math::LogOp>(op, newResultType,
                                             adaptor.getSource());
    return success();
  }
};

struct ConvertExtract : public OpConversionPattern<cuda_tile::ExtractOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::ExtractOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // extract %src[i0, ..., iN] : tile<S> -> tile<R> takes the block
    // [i_d * R_d, (i_d+1) * R_d) along each dim. Lower to one tt.gather per
    // dim whose block is smaller than the source dim (tt.gather is lowered
    // by both the NVIDIA and Intel backends); full-size dims pass through
    // untouched. Untyped operand access: the typed accessor asserts when a
    // producer was already converted.
    auto srcTileTy = dyn_cast<cuda_tile::TileType>(op->getOperand(0).getType());
    auto resTileTy = dyn_cast<cuda_tile::TileType>(op.getResult().getType());
    if (!srcTileTy || !resTileTy)
      return failure();
    ArrayRef<int64_t> srcShape = srcTileTy.getShape();
    ArrayRef<int64_t> resShape = resTileTy.getShape();
    if (srcShape.size() != resShape.size() || srcShape.empty())
      return op.emitOpError("POC: extract rank mismatch or scalar source");
    auto srcTy = dyn_cast<RankedTensorType>(adaptor.getSource().getType());
    if (!srcTy)
      return failure();
    Location loc = op.getLoc();

    Value cur = adaptor.getSource();
    SmallVector<int64_t> curShape(srcShape.begin(), srcShape.end());
    auto indices = adaptor.getIndices();
    for (unsigned d = 0; d < srcShape.size(); ++d) {
      int64_t blockSize = resShape[d];
      if (blockSize == srcShape[d])
        continue; // full slice: dim untouched
      if (srcShape[d] % blockSize != 0)
        return op.emitOpError("POC: extract block size does not divide source");

      // index tensor: curShape with dim d replaced by blockSize, filled with
      // i_d * blockSize + [0, blockSize).
      SmallVector<int64_t> idxShape(curShape.begin(), curShape.end());
      idxShape[d] = blockSize;
      auto idxTy = RankedTensorType::get(idxShape, rewriter.getI32Type());

      // 1-D base iota [0, blockSize).
      auto base1dTy = RankedTensorType::get({blockSize}, rewriter.getI32Type());
      SmallVector<APInt> baseVals;
      for (int64_t i = 0; i < blockSize; ++i)
        baseVals.push_back(APInt(32, i));
      auto base1d = arith::ConstantOp::create(
          rewriter, loc, base1dTy, DenseElementsAttr::get(base1dTy, baseVals));

      // offset = i_d * blockSize, splat over the 1-D tensor.
      if (d >= indices.size())
        return op.emitOpError("POC: extract missing index for dim");
      auto blkCst = arith::ConstantOp::create(
          rewriter, loc, rewriter.getI32Type(),
          rewriter.getI32IntegerAttr(blockSize));
      auto scaled = arith::MulIOp::create(rewriter, loc, indices[d], blkCst);
      auto offSplat = tt::SplatOp::create(
          rewriter, loc,
          RankedTensorType::get({blockSize}, rewriter.getI32Type()), scaled);
      auto idx1d = arith::AddIOp::create(rewriter, loc, base1d, offSplat);

      // reshape 1-D -> (1, ..., blockSize, ..., 1), then broadcast to idxShape.
      SmallVector<int64_t> unitShape(idxShape.size(), 1);
      unitShape[d] = blockSize;
      auto unitTy = RankedTensorType::get(unitShape, rewriter.getI32Type());
      auto unit = tt::ReshapeOp::create(rewriter, loc, unitTy, idx1d);
      auto idxFull = tt::BroadcastOp::create(rewriter, loc, idxTy, unit);

      auto outTy =
          RankedTensorType::get(idxShape, srcTy.getElementType());
      cur = triton::GatherOp::create(rewriter, loc, outTy, cur, idxFull, d);
      curShape = idxShape;
    }
    rewriter.replaceOp(op, cur);
    return success();
  }
};

// POC: `assume` carries information (divisibility, bounds) that has no home
// in the reverse translation yet, so it is dropped.
struct ConvertAssume : public OpConversionPattern<cuda_tile::AssumeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cuda_tile::AssumeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOp(op, adaptor.getOperands());
    return success();
  }
};

// Token operands of `continue` are pure ordering plumbing: the loop's
// token result is only ever consumed by another continue or a nested
// loop's token init, both of which are dropped too. Dropping them first
// breaks the inner/outer cycle in nested token loops (the inner loop's
// token result is the outer body's `continue` operand), letting
// DropTokenLoopArgs rewrite in any order.
struct DropContinueTokenOperands
    : public OpRewritePattern<cuda_tile::ContinueOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult
  matchAndRewrite(cuda_tile::ContinueOp op,
                  PatternRewriter &rewriter) const override {
    bool hasToken = false;
    for (Value v : op.getOperands())
      if (isa<cuda_tile::TokenType>(v.getType()))
        hasToken = true;
    if (!hasToken)
      return failure();
    SmallVector<Value> newOperands;
    for (Value v : op.getOperands())
      if (!isa<cuda_tile::TokenType>(v.getType()))
        newOperands.push_back(v);
    rewriter.replaceOpWithNewOp<cuda_tile::ContinueOp>(op, newOperands);
    return success();
  }
};

// Removes token-typed iter args from a for loop: after the loads/stores
// dropped their token inputs, the token args flow nowhere. This is required
// for token-threaded loops (`for ... iter_values(%t = %tok) -> (token)`),
// which have no Triton equivalent (scf.for has no token concept).
struct DropBreakTokenOperands : public OpRewritePattern<cuda_tile::BreakOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult
  matchAndRewrite(cuda_tile::BreakOp op,
                  PatternRewriter &rewriter) const override {
    SmallVector<Value> newOperands;
    bool changed = false;
    for (Value v : op.getOperands()) {
      if (isa<cuda_tile::TokenType>(v.getType()))
        changed = true;
      else
        newOperands.push_back(v);
    }
    if (!changed)
      return failure();
    rewriter.replaceOpWithNewOp<cuda_tile::BreakOp>(op, newOperands);
    return success();
  }
};

// Removes token-typed results from an `if` (e.g. a guarded store whose
// result token is threaded out of the branch): both branches yield a token
// that only orders later token-ordered ops, which are themselves dropped.
// Remaining uses of a token result are redirected to a fresh `make_token`
// placed before the if (dominance-valid, and erased once unused).
struct DropTokenIfResults : public OpRewritePattern<cuda_tile::IfOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult
  matchAndRewrite(cuda_tile::IfOp op,
                  PatternRewriter &rewriter) const override {
    SmallVector<Type> newTypes;
    bool hasToken = false;
    for (Type t : op->getResultTypes()) {
      if (isa<cuda_tile::TokenType>(t))
        hasToken = true;
      else
        newTypes.push_back(t);
    }
    if (!hasToken)
      return failure();

    rewriter.setInsertionPoint(op);
    Value placeholder;
    for (OpResult res : op->getResults()) {
      if (!isa<cuda_tile::TokenType>(res.getType()) || res.use_empty())
        continue;
      if (!placeholder)
        placeholder =
            cuda_tile::MakeTokenOp::create(rewriter, op.getLoc(),
                                           res.getType());
      rewriter.replaceAllUsesWith(res, placeholder);
    }

    auto newIf = cuda_tile::IfOp::create(rewriter, op.getLoc(), newTypes,
                                         op->getOperand(0));
    for (auto [oldRegion, newRegion] :
         llvm::zip(op->getRegions(), newIf->getRegions())) {
      rewriter.inlineRegionBefore(oldRegion, newRegion, newRegion.end());
      if (newRegion.empty())
        continue;
      auto yield =
          dyn_cast<cuda_tile::YieldOp>(newRegion.front().getTerminator());
      if (!yield)
        continue;
      SmallVector<Value> operands;
      for (Value v : yield->getOperands())
        if (!isa<cuda_tile::TokenType>(v.getType()))
          operands.push_back(v);
      rewriter.setInsertionPoint(yield);
      rewriter.replaceOpWithNewOp<cuda_tile::YieldOp>(yield, operands);
    }

    unsigned next = 0;
    for (OpResult res : op->getResults()) {
      if (isa<cuda_tile::TokenType>(res.getType()))
        continue;
      rewriter.replaceAllUsesWith(res, newIf->getResult(next++));
    }
    rewriter.eraseOp(op);
    return success();
  }
};

struct DropTokenLoopArgs : public OpRewritePattern<cuda_tile::ForOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult
  matchAndRewrite(cuda_tile::ForOp op,
                  PatternRewriter &rewriter) const override {
    auto initValues = op.getInitValues();
    SmallVector<unsigned> tokenIdxs;
    for (auto [i, v] : llvm::enumerate(initValues))
      if (isa<cuda_tile::TokenType>(v.getType()))
        tokenIdxs.push_back(i);
    if (tokenIdxs.empty())
      return failure();

    // Token plumbing is being deleted wholesale, so any remaining uses of a
    // token arg or token result are redirected to the loop's token init
    // value (always dominance-valid: the init is defined before the loop).
    // Typical uses: a nested token loop's init (arg) and the enclosing
    // loop's `continue` (result) — both dropped when those loops rewrite.
    // Note the block args are [loopIdx, iterValues...]: iter value i lives
    // at block arg i+1.
    Block *body = &op.getRegion().front();
    for (unsigned i : tokenIdxs) {
      Value init = op.getInitValues()[i];
      rewriter.replaceAllUsesWith(body->getArgument(i + 1), init);
      rewriter.replaceAllUsesWith(op->getResult(i), init);
    }

    // Rebuild the loop without the token iter args, move the body ops over,
    // and drop the token operands of the continue.
    SmallVector<Value> newInit;
    for (auto [i, v] : llvm::enumerate(initValues))
      if (!isa<cuda_tile::TokenType>(v.getType()))
        newInit.push_back(v);
    // Untyped bound access: in the cloned entry the bounds may already carry
    // converted scalar types (entry args are signature-converted), so the
    // typed accessors would assert.
    auto newFor = cuda_tile::ForOp::create(
        rewriter, op.getLoc(), op->getOperand(0), op->getOperand(1),
        op->getOperand(2), newInit,
        [](OpBuilder &b, Location loc, Value, ValueRange) {
          // Materialize the terminator eagerly: the body must be non-empty
          // (front()) before the ops are moved in.
          cuda_tile::ContinueOp::create(b, loc);
        });

    IRMapping mapping;
    Block *newBody = &newFor.getRegion().front();
    unsigned nextArg = 0;
    for (auto [i, arg] : llvm::enumerate(body->getArguments())) {
      if (isa<cuda_tile::TokenType>(arg.getType()))
        continue; // token args are verified unused
      mapping.map(arg, newBody->getArgument(nextArg++));
    }
    while (!isa<cuda_tile::ContinueOp>(body->front())) {
      Operation *op = &body->front();
      // Append before the new body's terminator to preserve program order.
      rewriter.moveOpBefore(op, newBody->getTerminator());
    }
    // Remap the moved ops' uses of the old block args (loopIdx included) to
    // the new ones.
    for (auto [i, arg] : llvm::enumerate(body->getArguments()))
      if (!isa<cuda_tile::TokenType>(arg.getType()))
        rewriter.replaceAllUsesWith(arg, mapping.lookup(
                                            body->getArgument(i)));
    // Fix the continue: drop the token operands. The new body already has
    // the implicit empty ContinueOp terminator; replace it.
    auto cont = cast<cuda_tile::ContinueOp>(body->getTerminator());
    SmallVector<Value> newOperands;
    for (auto [i, v] : llvm::enumerate(cont.getOperands()))
      if (!isa<cuda_tile::TokenType>(v.getType()))
        newOperands.push_back(v);
    auto oldTerminator =
        cast<cuda_tile::ContinueOp>(newBody->getTerminator());
    rewriter.setInsertionPointToEnd(newBody);
    cuda_tile::ContinueOp::create(rewriter, cont.getLoc(), newOperands);
    rewriter.eraseOp(oldTerminator);
    rewriter.eraseOp(cont);

    // Token results are dropped (verified unused); the rest map to the new
    // loop's results.
    unsigned nextResult = 0;
    for (auto [i, v] : llvm::enumerate(initValues)) {
      if (isa<cuda_tile::TokenType>(v.getType()))
        continue;
      rewriter.replaceAllUsesWith(op->getResult(i),
                                  newFor.getResult(nextResult++));
    }
    rewriter.eraseOp(op);
    return success();
  }
};

struct DropTokenLoopIterArgs : public OpRewritePattern<cuda_tile::LoopOp> {
  using OpRewritePattern::OpRewritePattern;

  // Same treatment as DropTokenLoopArgs, for the general `loop` construct
  // (while-shaped, with break): token iter values are dropped, remaining
  // uses of the token arg/result are redirected to the init value.
  LogicalResult
  matchAndRewrite(cuda_tile::LoopOp op,
                  PatternRewriter &rewriter) const override {
    auto initValues = op.getInitValues();
    SmallVector<unsigned> tokenIdxs;
    for (auto [i, v] : llvm::enumerate(initValues))
      if (isa<cuda_tile::TokenType>(v.getType()))
        tokenIdxs.push_back(i);
    if (tokenIdxs.empty())
      return failure();

    Block *body = &op.getRegion().front();
    for (unsigned i : tokenIdxs) {
      Value init = initValues[i];
      rewriter.replaceAllUsesWith(body->getArgument(i), init);
      rewriter.replaceAllUsesWith(op->getResult(i), init);
    }

    SmallVector<Type> newTypes;
    SmallVector<Value> newInit;
    for (auto [i, v] : llvm::enumerate(initValues))
      if (!isa<cuda_tile::TokenType>(v.getType())) {
        newTypes.push_back(op->getResult(i).getType());
        newInit.push_back(v);
      }
    auto newLoop = cuda_tile::LoopOp::create(rewriter, op.getLoc(), newTypes,
                                             newInit);
    // LoopOp::create leaves the region empty: create the body block with the
    // non-token arg types and an eager continue terminator.
    Block *newBody = rewriter.createBlock(&newLoop.getRegion());
    SmallVector<Location> argLocs(newTypes.size(), op.getLoc());
    newBody->addArguments(newTypes, argLocs);
    cuda_tile::ContinueOp::create(rewriter, op.getLoc());

    IRMapping mapping;
    unsigned nextArg = 0;
    for (auto [i, arg] : llvm::enumerate(body->getArguments())) {
      if (isa<cuda_tile::TokenType>(arg.getType()))
        continue;
      mapping.map(arg, newBody->getArgument(nextArg++));
    }
    // Move ops before the terminator (the body ends with an explicit
    // `continue`; the implicit terminator sits behind it or is it).
    if (getenv("DUMP_TOKENPASS"))
      llvm::errs() << "=== LoopIterArgs: body ops=" << body->getOperations().size()
                   << " newBody ops=" << newBody->getOperations().size() << "\n";
    while (!body->getOperations().empty()) {
      Operation *move = &body->front();
      if (isa<cuda_tile::ContinueOp>(move) && body->getOperations().size() == 1)
        break;
      rewriter.moveOpBefore(move, newBody->getTerminator());
    }
    if (getenv("DUMP_TOKENPASS"))
      llvm::errs() << "=== LoopIterArgs after move: body ops="
                   << body->getOperations().size() << "\n";
    for (auto [i, arg] : llvm::enumerate(body->getArguments()))
      if (!isa<cuda_tile::TokenType>(arg.getType()))
        rewriter.replaceAllUsesWith(arg, mapping.lookup(arg));

    // The moved trailing continue: drop token operands.
    auto cont = cast<cuda_tile::ContinueOp>(body->getTerminator());
    SmallVector<Value> newOperands;
    for (auto v : cont.getOperands())
      if (!isa<cuda_tile::TokenType>(v.getType()))
        newOperands.push_back(v);
    // Replace the implicit terminator with the token-dropping continue.
    Operation *implicitTerm = newBody->getTerminator();
    rewriter.setInsertionPointToEnd(newBody);
    cuda_tile::ContinueOp::create(rewriter, cont.getLoc(), newOperands);
    rewriter.eraseOp(implicitTerm);
    rewriter.eraseOp(cont);

    unsigned nextResult = 0;
    for (auto [i, v] : llvm::enumerate(initValues)) {
      if (isa<cuda_tile::TokenType>(v.getType()))
        continue;
      rewriter.replaceAllUsesWith(op->getResult(i),
                                  newLoop->getResult(nextResult++));
    }
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

//===----------------------------------------------------------------------===//
// Token dropping (shared by the standalone pass and the reverse conversion)
//===----------------------------------------------------------------------===//

namespace {

LogicalResult dropTokenInputs(Operation *scope) {
  MLIRContext *context = scope->getContext();
  RewritePatternSet tokenPatterns(context);
  tokenPatterns
      .add<DropLoadTokenInput, DropStoreTokenInput, DropLoadViewTokenInput,
           DropStoreViewTokenInput, DropContinueTokenOperands,
           DropTokenLoopArgs, DropTokenLoopIterArgs, DropBreakTokenOperands,
           DropAtomicRmwTokenInput, DropAtomicRedViewTokenInput,
           DropTokenIfResults, EraseMakeToken,
           EraseJoinTokens>(context);
  FrozenRewritePatternSet frozen(std::move(tokenPatterns));
  // Token dropping cascades (store input -> loop iter arg -> make_token)
  // and greedy rewriting does not re-enqueue parent ops after in-body
  // changes, so iterate until the token count reaches a fixpoint.
  auto tokenCount = [&]() {
    size_t count = 0;
    scope->walk([&](Operation *op) {
      for (Type ty : op->getResultTypes())
        if (isa<cuda_tile::TokenType>(ty))
          count++;
      for (Region &region : op->getRegions())
        for (BlockArgument arg : region.front().getArguments())
          if (isa<cuda_tile::TokenType>(arg.getType()))
            count++;
    });
    return count;
  };
  size_t last = tokenCount();
  while (last > 0) {
    if (failed(applyPatternsGreedily(scope, frozen)))
      return failure();
    size_t now = tokenCount();
    if (now == last)
      break; // no progress; remaining tokens are genuinely used
    last = now;
  }
  return success();
}

// Early-return guards (`if (c) { return } else {}`, emitted by cuTile for
// grid-boundary checks) cannot be expressed in structured control flow: an
// scf.if cannot terminate the enclosing function. Rewrite each guard as
// `if (c) { yield } else { <remainder of the block> }`, which has the same
// semantics because the if has no results. Guards nested in loops or inside
// other regions are rejected (they would need to skip the enclosing regions
// too). Repeated top-level guards nest into each other's else branch, so
// iterate until no candidates remain.
static LogicalResult guardEarlyReturns(triton::FuncOp func) {
  bool changed = true;
  while (changed) {
    changed = false;
    SmallVector<cuda_tile::IfOp> guards;
    func->walk([&](cuda_tile::IfOp ifOp) {
      if (ifOp->getNumResults() != 0 || ifOp.getThenRegion().empty())
        return;
      Block &thenBlock = ifOp.getThenRegion().front();
      // The then-region must end in `return`. Ops before it (e.g. a guarded
      // zero-fill store before bailing out) stay in the then branch.
      if (!isa<cuda_tile::ReturnOp>(thenBlock.getTerminator()))
        return;
      // POC: only guards directly in the function body are supported.
      if (ifOp->getParentOp() != func)
        return;
      guards.push_back(ifOp);
    });
    for (cuda_tile::IfOp ifOp : guards) {
      Location loc = ifOp.getLoc();
      OpBuilder builder(ifOp.getContext());
      // 1. The then-region's `return` becomes a plain `yield`.
      Block &thenBlock = ifOp.getThenRegion().front();
      thenBlock.getTerminator()->erase();
      builder.setInsertionPointToEnd(&thenBlock);
      cuda_tile::YieldOp::create(builder, loc);

      // 2. Split the parent block right after the if: everything after the
      //    guard belongs into the else branch.
      Block *parent = ifOp->getBlock();
      Block *rest = parent->splitBlock(++Block::iterator(ifOp));

      // 3. Move the remainder into the else branch.
      Block *elseBlock;
      if (ifOp.getElseRegion().empty()) {
        elseBlock = builder.createBlock(&ifOp.getElseRegion(),
                                        ifOp.getElseRegion().end());
      } else {
        elseBlock = &ifOp.getElseRegion().front();
      }
      Operation *elseTerm = elseBlock->getTerminator();
      for (Operation &o : llvm::make_early_inc_range(rest->without_terminator()))
        o.moveBefore(elseBlock, elseTerm ? elseTerm->getIterator()
                                         : elseBlock->end());

      // 4. Terminator juggling: the remainder's terminator is the function's
      //    tt.return at the top level, or the enclosing region's yield when
      //    the guard nests inside an earlier guard's else branch.
      if (isa<triton::ReturnOp>(rest->getTerminator()) ||
          isa<cuda_tile::ReturnOp>(rest->getTerminator())) {
        // The function terminator stays outside; the else branch ends with a
        // fresh yield (unless one is already there) and the enclosing block
        // regains its tt.return.
        if (!elseTerm) {
          builder.setInsertionPointToEnd(elseBlock);
          cuda_tile::YieldOp::create(builder, loc);
        }
        builder.setInsertionPointToEnd(parent);
        triton::ReturnOp::create(builder, loc);
      } else {
        // A yield: reuse it as the else terminator and give the enclosing
        // block a fresh one.
        Operation *restTerm = rest->getTerminator();
        if (elseTerm)
          restTerm->erase();
        else
          restTerm->moveBefore(elseBlock, elseBlock->end());
        builder.setInsertionPointToEnd(parent);
        cuda_tile::YieldOp::create(builder, loc);
      }
      rest->erase();
      changed = true;
    }
  }
  return success();
}

} // namespace

//===----------------------------------------------------------------------===//
// Pass implementation
//===----------------------------------------------------------------------===//

namespace {

struct ConvertCudaTileToTriton
    : public mlir::triton::impl::ConvertCudaTileToTritonBase<
          ConvertCudaTileToTriton> {
  using mlir::triton::impl::ConvertCudaTileToTritonBase<
      ConvertCudaTileToTriton>::ConvertCudaTileToTritonBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext *context = &getContext();
    CudaTileToTritonTypeConverter typeConverter(context);

    // 1. Lower every `entry` into a fresh `tt.func` at the top-level module
    //    (signature converted, body cloned), remembering the originals.
    SmallVector<cuda_tile::EntryOp> entries;
    module->walk([&](cuda_tile::EntryOp entry) { entries.push_back(entry); });
    if (entries.empty())
      return;

    SmallVector<triton::FuncOp> funcs;
    for (cuda_tile::EntryOp entry : entries) {
      triton::FuncOp func = lowerEntry(module, entry, typeConverter);
      if (!func)
        return signalPassFailure();
      funcs.push_back(func);
    }

    // 2. Erase the `cuda_tile.module` wrappers (this also erases the original
    //    entries cloned in step 1).
    SmallVector<Operation *> cudaModules;
    module->walk([&](Operation *op) {
      if (isa<cuda_tile::ModuleOp>(op))
        cudaModules.push_back(op);
    });
    for (Operation *op : llvm::reverse(cudaModules))
      op->erase();

    // 3. Drop token inputs from loads/stores and erase dead `make_token`s so
    //    the dialect conversion below never sees live token values.
    //    Tokens are dropped both before and after the guard rewrite: a guard
    //    whose else branch yields a token (store-then-return guards) only
    //    becomes result-free -- and thus rewritable -- once its token results
    //    are gone, and the rewrite itself can expose new dead tokens.
    for (triton::FuncOp func : funcs) {
      if (failed(dropTokenInputs(func))) {
        func->emitOpError("POC: failed to drop token inputs");
        return signalPassFailure();
      }
      if (failed(guardEarlyReturns(func))) {
        func->emitOpError("POC: failed to lower early-return guards");
        return signalPassFailure();
      }
      if (failed(dropTokenInputs(func))) {
        func->emitOpError("POC: failed to drop token inputs");
        return signalPassFailure();
      }
      annotateStrideDivisibility(func);
    }

    for (triton::FuncOp func : funcs)
      if (getenv("DUMP_PRECONVERT"))
        llvm::errs() << "=== POST-TOKEN-PASS ===\n" << func << "\n";

    if (getenv("DUMP_PRECONVERT")) {
      llvm::errs() << "=== PRE-CONVERT (pre-token-pass) ===\n";
      for (triton::FuncOp func : funcs)
        llvm::errs() << func << "\n";
    }

    // 4. Convert the cloned bodies from cuda_tile ops to Triton ops.
    ConversionTarget target(*context);
    target.addLegalDialect<triton::TritonDialect, arith::ArithDialect,
                           math::MathDialect, scf::SCFDialect>();
    target.addIllegalDialect<cuda_tile::CudaTileDialect>();
    // The view-defining ops become unrealized_conversion_cast markers that
    // carry the descriptor metadata until their consumers are converted.
    target.addLegalOp<UnrealizedConversionCastOp>();

    RewritePatternSet patterns(context);
    // Descriptors are shared across all views of the same tensor view.
    DenseMap<Operation *, Value> descCache;
    patterns.add<
        /* clang-format off */
        ConvertAssume,
        ConvertIota,
        ConvertConstant,
        ConvertReshape,
        ConvertBroadcast,
        ConvertOffset,
        ConvertLoadPtrTko,
        ConvertAtomicRmwTko,
        ConvertAtomicRedViewTko,
        ConvertStorePtrTko,
        ConvertAddF,
        ConvertSubF,
        ConvertDivF,
        ConvertMulF,
        ConvertNegF,
        ConvertExp,
        ConvertExp2,
        ConvertFma,
        ConvertIToF,
        ConvertRsqrt,
        ConvertMaxF,
        ConvertGetNumTileBlocks,
        ConvertReduce,
        ConvertScan,
        ConvertCmpF,
        ConvertAbsF,
        ConvertTanH,
        ConvertLog,
        ConvertExtract,
        ConvertAddI,
        ConvertMulI,
        ConvertSubI,
        ConvertDivI,
        ConvertRemI,
        ConvertMinI,
        ConvertMaxI,
        ConvertCmpI,
        ConvertAndI,
        ConvertXOrI,
        ConvertShRI,
        ConvertShLI,
        ConvertTruncI,
        ConvertIntToPtr,
        ConvertOrI,
        ConvertSelect,
        ConvertExtI,
        ConvertFToF,
        ConvertGetTileBlockId,
        ConvertIf,
        ConvertPermute,
        ConvertLog2,
        ConvertForOp,
        ConvertLoop,
        ConvertContinue,
        ConvertYield,
        ConvertMakeTensorView,
        ConvertMakePartitionView,
        ConvertGetIndexSpaceShape
        /* clang-format on */
        >(typeConverter, context);
    patterns.add<ConvertMmaF>(typeConverter, context, f32DotMode.getValue());
    patterns.add<ConvertLoadViewTko, ConvertStoreViewTko>(
        typeConverter, context, descCache, plainLoads, autoPlainLoads,
        maxTmaTileBytes);
    FrozenRewritePatternSet frozen(std::move(patterns));

    for (triton::FuncOp func : funcs) {
      if (failed(applyFullConversion(func, target, frozen)))
        return signalPassFailure();
      // 5. Erase the now-dead marker casts (leftover ones would be invalid
      //    IR carrying cuda_tile view types).
      bool changed = true;
      while (changed) {
        changed = false;
        SmallVector<Operation *> dead;
        func->walk([&](UnrealizedConversionCastOp cast) {
          if (cast->getResult(0).use_empty())
            dead.push_back(cast);
        });
        for (Operation *op : dead) {
          op->erase();
          changed = true;
        }
      }
    }
  }

private:
  triton::FuncOp lowerEntry(ModuleOp module, cuda_tile::EntryOp entry,
                            TypeConverter &typeConverter) const {
    OpBuilder builder(module.getContext());
    builder.setInsertionPointToEnd(module.getBody());
    Location loc = entry.getLoc();

    SmallVector<Type> argTypes;
    if (failed(typeConverter.convertTypes(entry.getArgumentTypes(), argTypes))) {
      entry.emitOpError("failed to convert entry signature");
      return {};
    }

    auto funcType =
        FunctionType::get(module.getContext(), argTypes, /*results=*/{});
    auto func = triton::FuncOp::create(builder, loc, entry.getSymName(),
                                       funcType);
    func->setAttr("sym_visibility", builder.getStringAttr("public"));
    builder.setInsertionPointToEnd(&func.getBody().emplaceBlock());

    // Map the (tile-typed) entry block arguments to the converted tt.func
    // block arguments, then clone the body. The clone still contains
    // cuda_tile ops with tile types; step 4 converts them.
    auto &body = func.getBody().front();
    IRMapping mapping;
    for (auto [oldArg, newType] :
         llvm::zip(entry.getBody().getArguments(), argTypes))
      mapping.map(oldArg, body.addArgument(newType, loc));

    for (Operation &op : entry.getBody().front().without_terminator()) {
      if (getenv("DUMP_PRECONVERT"))
        llvm::errs() << "CLONE: " << op.getName() << "\n";
      builder.clone(op, mapping);
    }
    triton::ReturnOp::create(builder, loc);
    return func;
  }
};

} // namespace

//===----------------------------------------------------------------------===//
// CudaTileDropTokens: standalone token-removal pass on CUDA Tile IR
//===----------------------------------------------------------------------===//

namespace {

struct CudaTileDropTokens
    : public mlir::triton::impl::CudaTileDropTokensBase<CudaTileDropTokens> {
  using mlir::triton::impl::CudaTileDropTokensBase<
      CudaTileDropTokens>::CudaTileDropTokensBase;

  void runOnOperation() override {
    if (failed(dropTokenInputs(getOperation())))
      return signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass>
mlir::triton::createConvertCudaTileToTritonPass() {
  return std::make_unique<ConvertCudaTileToTriton>();
}

std::unique_ptr<Pass>
mlir::triton::createCudaTileDropTokensPass() {
  return std::make_unique<CudaTileDropTokens>();
}
