module {
hal.executable public @qb_dispatch_1 {
  hal.executable.variant public @rocm_hsaco_fb target(<"rocm", "rocm-hsaco-fb", {abi = "hip", iree.encoding.resolver = #iree_gpu.gpu_encoding_resolver<>, iree_codegen.default_tuning_spec = #rocm.builtin.tuning_module<"iree_default_tuning_spec_strix-halo.mlir">, iree_codegen.target_info = #iree_gpu.target<arch = "gfx1151", features = "", wgp = <compute = fp64|fp32|fp16|int64|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, mma = [<WMMAR3_F32_16x16x16_F16>, <WMMAR3_F16_16x16x16_F16>, <WMMAR3_F32_16x16x16_BF16>, <WMMAR3_BF16_16x16x16_BF16>, <WMMAR3_I32_16x16x16_I8>], subgroup_size_choices = [32, 64], max_workgroup_sizes = [1024, 1024, 1024], max_thread_count_per_workgroup = 1024, max_workgroup_memory_bytes = 65536, max_workgroup_counts = [2147483647, 2147483647, 2147483647], max_load_instruction_bits = 128, simds_per_wgp = 4, vgpr_space_bits = 8192, workgroup_memory_bank_count = 64>, chip = <wgp_count = 20, sku = "strix-halo">>, ukernels = "none"}>) {
    hal.executable.export public @qb_dispatch_1_matmul_like_2048x32768x1280_bf16xbf16xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @qb_dispatch_1_matmul_like_2048x32768x1280_bf16xbf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = #iree_gpu.pipeline<TileAndFuse> workgroup_size = [128, 1, 1] subgroup_size = 32, {gpu_pipeline_options = #iree_gpu.pipeline_options<prefetch_num_stages = 2, no_reduce_shared_memory_bank_conflicts = false, use_igemm_convolution = false>}>} {
        %cst = arith.constant 0.000000e+00 : f32
        %c16_i32 = arith.constant 16 : i32
        %c1_i32 = arith.constant 1 : i32
        %c32767_i32 = arith.constant 32767 : i32
        %c0 = arith.constant 0 : index
        %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : memref<2048x1280xbf16, #hal.descriptor_type<storage_buffer>>
        %1 = amdgpu.fat_raw_buffer_cast %0 resetOffset : memref<2048x1280xbf16, #hal.descriptor_type<storage_buffer>> to memref<2048x1280xbf16, #amdgpu.address_space<fat_raw_buffer>>
        %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : memref<5406720xi64, #hal.descriptor_type<storage_buffer>>
        %3 = amdgpu.fat_raw_buffer_cast %2 resetOffset : memref<5406720xi64, #hal.descriptor_type<storage_buffer>> to memref<5406720xi64, #amdgpu.address_space<fat_raw_buffer>>
        %4 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(Indirect) : memref<2048x32768xf32, #hal.descriptor_type<storage_buffer>>
        %5 = amdgpu.fat_raw_buffer_cast %4 resetOffset : memref<2048x32768xf32, #hal.descriptor_type<storage_buffer>> to memref<2048x32768xf32, #amdgpu.address_space<fat_raw_buffer>>
        %6 = iree_codegen.load_from_buffer %1 : memref<2048x1280xbf16, #amdgpu.address_space<fat_raw_buffer>> -> tensor<2048x1280xbf16>
        %7 = iree_codegen.load_from_buffer %3 : memref<5406720xi64, #amdgpu.address_space<fat_raw_buffer>> -> tensor<5406720xi64>
    %de = tensor.empty() : tensor<32768x1280xbf16>
    %decoded_w = linalg.generic {
      indexing_maps = [affine_map<(m,k)->(m,k)>],
      iterator_types = ["parallel","parallel"]}
      outs(%de : tensor<32768x1280xbf16>) {
      ^bb0(%unused:bf16):
        %row=linalg.index 0 : index
        %k=linalg.index 1 : index
        %stride=arith.constant 1320 : index
        %block_size=arith.constant 256 : index
        %physical_size=arith.constant 264 : index
        %prefix=arith.constant 8 : index
        %group_size=arith.constant 32 : index
        %rowbase=arith.muli %row,%stride : index
        %block=arith.divui %k,%block_size : index
        %within=arith.remui %k,%block_size : index
        %blockbase=arith.muli %block,%physical_size : index
        %base=arith.addi %rowbase,%blockbase : index
        %code_offset=arith.addi %within,%prefix : index
        %code_address=arith.addi %base,%code_offset : index
        %group=arith.divui %within,%group_size : index
        %scale_address=arith.addi %base,%group : index
        %code_word_address=arith.divui %code_address,%prefix : index
        %scale_word_address=arith.divui %scale_address,%prefix : index
        %code_word=tensor.extract %7[%code_word_address] : tensor<5406720xi64>
        %scale_word=tensor.extract %7[%scale_word_address] : tensor<5406720xi64>
        %code_byte=arith.remui %code_address,%prefix : index
        %scale_byte=arith.remui %scale_address,%prefix : index
        %code_bit=arith.muli %code_byte,%prefix : index
        %scale_bit=arith.muli %scale_byte,%prefix : index
        %code_shift=arith.index_castui %code_bit : index to i64
        %scale_shift=arith.index_castui %scale_bit : index to i64
        %code_bits=arith.shrui %code_word,%code_shift : i64
        %scale_word_bits=arith.shrui %scale_word,%scale_shift : i64
        %code=arith.trunci %code_bits : i64 to i8
        %scale=arith.trunci %scale_word_bits : i64 to i8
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
    } -> tensor<32768x1280xbf16>


        %8 = tensor.empty() : tensor<2048x32768xf32>
        %9 = linalg.fill ins(%cst : f32) outs(%8 : tensor<2048x32768xf32>) -> tensor<2048x32768xf32>
        %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%6, %decoded_w : tensor<2048x1280xbf16>, tensor<32768x1280xbf16>) outs(%9 : tensor<2048x32768xf32>) attrs =  {lowering_config = #iree_gpu.lowering_config<{mma_kind = #iree_gpu.mma_layout<WMMAR3_F32_16x16x16_BF16>, promote_operands = [0, 1], reduction = [0, 0, 2], subgroup = [4, 4, 0], workgroup = [128, 128, 0]}>} {
        ^bb0(%in: bf16, %in_0: bf16, %out: f32):
          %12 = arith.extf %in : bf16 to f32
          %13 = arith.extf %in_0 : bf16 to f32
          %14 = arith.mulf %12, %13 : f32
          %15 = arith.addf %out, %14 : f32
          linalg.yield %15 : f32
        } -> tensor<2048x32768xf32>
        %11 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%10 : tensor<2048x32768xf32>) outs(%8 : tensor<2048x32768xf32>) {
        ^bb0(%in: f32, %out: f32):
          %12 = arith.bitcast %in : f32 to i32
          %13 = arith.shrui %12, %c16_i32 : i32
          %14 = arith.andi %13, %c1_i32 : i32
          %15 = arith.addi %14, %c32767_i32 : i32
          %16 = arith.addi %12, %15 : i32
          %17 = arith.shrui %16, %c16_i32 : i32
          %18 = arith.trunci %17 : i32 to i16
          %19 = arith.bitcast %18 : i16 to bf16
          %20 = arith.extf %19 : bf16 to f32
          linalg.yield %20 : f32
        } -> tensor<2048x32768xf32>
        iree_codegen.store_to_buffer %11, %5 : tensor<2048x32768xf32> into memref<2048x32768xf32, #amdgpu.address_space<fat_raw_buffer>>
        return
      }
      iree_codegen.dispatch_config @qb_dispatch_1_matmul_like_2048x32768x1280_bf16xbf16xf32 {
      ^bb0(%arg0: !hal.device):
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        iree_codegen.yield %x, %y, %z : index, index, index
      }
    }
  }
}

}
