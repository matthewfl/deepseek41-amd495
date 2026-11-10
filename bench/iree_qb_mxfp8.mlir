// Exact standalone Q_B orientation: physical X[token,K], W[channel,K].
// Runtime packed264B MXFP8 weights; exact tile decoder and canonical BF16 output boundary.
module {
  func.func @qb(%x: tensor<2048x1280xbf16>, %encoded: tensor<32768x5x264xi8>)
      -> tensor<2048x32768xf32> attributes {iree.module.export} {
    %codes = tensor.extract_slice %encoded[0,0,8] [32768,5,256] [1,1,1] : tensor<32768x5x264xi8> to tensor<32768x5x256xi8>
    %scales = tensor.extract_slice %encoded[0,0,0] [32768,5,8] [1,1,1] : tensor<32768x5x264xi8> to tensor<32768x5x8xi8>
    %de = tensor.empty() : tensor<32768x5x256xbf16>
    %decoded = linalg.generic {
      indexing_maps = [affine_map<(m,b,t)->(m,b,t)>, affine_map<(m,b,t)->(m,b,t floordiv 32)>, affine_map<(m,b,t)->(m,b,t)>],
      iterator_types = ["parallel","parallel","parallel"]}
      ins(%codes,%scales : tensor<32768x5x256xi8>,tensor<32768x5x8xi8>) outs(%de : tensor<32768x5x256xbf16>) {
      ^bb0(%code:i8,%scale:i8,%unused:bf16):
        %c128=arith.constant 128 : i32
        %c127=arith.constant 127 : i32
        %c7=arith.constant 7 : i32
        %c8=arith.constant 8 : i32
        %c23=arith.constant 23 : i32
        %u=arith.extui %code : i8 to i32
        %sign=arith.andi %u,%c128 : i32
        %shifted_sign=arith.shli %sign,%c8 : i32
        %mag=arith.andi %u,%c127 : i32
        %shifted_mag=arith.shli %mag,%c7 : i32
        %half_bits=arith.ori %shifted_sign,%shifted_mag : i32
        %h16=arith.trunci %half_bits : i32 to i16
        %h=arith.bitcast %h16 : i16 to f16
        %value=arith.extf %h : f16 to f32
        %e=arith.extui %scale : i8 to i32
        %biased=arith.addi %e,%c8 : i32
        %scale_bits=arith.shli %biased,%c23 : i32
        %factor=arith.bitcast %scale_bits : i32 to f32
        %product=arith.mulf %value,%factor : f32
        %c16=arith.constant 16 : i32
        %c1=arith.constant 1 : i32
        %c7fff=arith.constant 32767 : i32
        %bits=arith.bitcast %product : f32 to i32
        %hi=arith.shrui %bits,%c16 : i32
        %lsb=arith.andi %hi,%c1 : i32
        %bias=arith.addi %c7fff,%lsb : i32
        %sum=arith.addi %bits,%bias : i32
        %top=arith.shrui %sum,%c16 : i32
        %short=arith.trunci %top : i32 to i16
        %bf=arith.bitcast %short : i16 to bf16
        linalg.yield %bf : bf16
    } -> tensor<32768x5x256xbf16>
    %w = tensor.collapse_shape %decoded [[0],[1,2]] : tensor<32768x5x256xbf16> into tensor<32768x1280xbf16>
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
    %output = tensor.empty() : tensor<2048x32768xf32>
    %rounded = linalg.generic {
        indexing_maps = [affine_map<(i,j) -> (i,j)>, affine_map<(i,j) -> (i,j)>],
        iterator_types = ["parallel", "parallel"]}
        ins(%dot : tensor<2048x32768xf32>) outs(%output : tensor<2048x32768xf32>) {
      ^bb0(%value: f32, %unused: f32):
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
        %promoted = arith.extf %bf : bf16 to f32
        linalg.yield %promoted : f32
    } -> tensor<2048x32768xf32>
    return %rounded : tensor<2048x32768xf32>
  }
}
