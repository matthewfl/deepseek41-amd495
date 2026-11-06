// Exact standalone Q_B orientation: physical X[token,K], W[channel,K].
// Runtime inputs; only scalar zero/bit masks are constants. No quantization.
module {
  func.func @qb(%x: tensor<2048x1280xbf16>, %w: tensor<32768x1280xbf16>)
      -> tensor<2048x32768xbf16> attributes {iree.module.export} {
    %zero = arith.constant 0.0 : f32
    %empty = tensor.empty() : tensor<2048x32768xf32>
    %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<2048x32768xf32>) -> tensor<2048x32768xf32>
    %dot = linalg.generic {
        indexing_maps = [affine_map<(m,n,k) -> (m,k)>, affine_map<(m,n,k) -> (n,k)>, affine_map<(m,n,k) -> (m,n)>],
        iterator_types = ["parallel", "parallel", "reduction"]}
        ins(%x, %w : tensor<2048x1280xbf16>, tensor<32768x1280xbf16>)
        outs(%init : tensor<2048x32768xf32>) {
      ^bb0(%a: bf16, %b: bf16, %acc: f32):
        %af = arith.extf %a : bf16 to f32
        %bf = arith.extf %b : bf16 to f32
        %product = arith.mulf %af, %bf : f32
        %sum = arith.addf %acc, %product : f32
        linalg.yield %sum : f32
    } -> tensor<2048x32768xf32>
    %output = tensor.empty() : tensor<2048x32768xbf16>
    %rounded = linalg.generic {
        indexing_maps = [affine_map<(i,j) -> (i,j)>, affine_map<(i,j) -> (i,j)>],
        iterator_types = ["parallel", "parallel"]}
        ins(%dot : tensor<2048x32768xf32>) outs(%output : tensor<2048x32768xbf16>) {
      ^bb0(%value: f32, %unused: bf16):
        // Canonical finite-F32 BF16 RNE: (bits + 0x7fff + ((bits>>16)&1))>>16.
        // Same source formula as bench/check_ck_wmma_dense.cpp::bf16.
        %c16 = arith.constant 16 : i32
        %c1 = arith.constant 1 : i32
        %c7fff = arith.constant 32767 : i32
        %bits = arith.bitcast %value : f32 to i32
        %hi = arith.shrui %bits, %c16 : i32
        %lsb = arith.andi %hi, %c1 : i32
        %bias = arith.addi %c7fff, %lsb : i32
        %sum = arith.addi %bits, %bias : i32
        %top = arith.shrui %sum, %c16 : i32
        %short = arith.trunci %top : i32 to i16
        %bf = arith.bitcast %short : i16 to bf16
        linalg.yield %bf : bf16
    } -> tensor<2048x32768xbf16>
    return %rounded : tensor<2048x32768xbf16>
  }
}
