	.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"
	.amdhsa_code_object_version 6
	.text
	.p2align	2                               ; -- Begin function old_acquire
	.type	old_acquire,@function
old_acquire:                            ; @old_acquire
; %bb.0:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	ds_load_b32 v0, v0
	s_waitcnt lgkmcnt(0)
	buffer_gl0_inv
	s_setpc_b64 s[30:31]
.Lfunc_end0:
	.size	old_acquire, .Lfunc_end0-old_acquire
                                        ; -- End function
	.set .Lold_acquire.num_vgpr, 1
	.set .Lold_acquire.num_agpr, 0
	.set .Lold_acquire.numbered_sgpr, 32
	.set .Lold_acquire.num_named_barrier, 0
	.set .Lold_acquire.private_seg_size, 0
	.set .Lold_acquire.uses_vcc, 0
	.set .Lold_acquire.uses_flat_scratch, 0
	.set .Lold_acquire.has_dyn_sized_stack, 0
	.set .Lold_acquire.has_recursion, 0
	.set .Lold_acquire.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Function info:
; codeLenInByte = 28
; TotalNumSgprs: 32
; NumVgprs: 1
; ScratchSize: 0
; MemoryBound: 0
	.text
	.p2align	2                               ; -- Begin function old_release
	.type	old_release,@function
old_release:                            ; @old_release
; %bb.0:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_waitcnt_vscnt null, 0x0
	ds_store_b32 v0, v1
	s_waitcnt lgkmcnt(0)
	s_setpc_b64 s[30:31]
.Lfunc_end1:
	.size	old_release, .Lfunc_end1-old_release
                                        ; -- End function
	.set .Lold_release.num_vgpr, 2
	.set .Lold_release.num_agpr, 0
	.set .Lold_release.numbered_sgpr, 32
	.set .Lold_release.num_named_barrier, 0
	.set .Lold_release.private_seg_size, 0
	.set .Lold_release.uses_vcc, 0
	.set .Lold_release.uses_flat_scratch, 0
	.set .Lold_release.has_dyn_sized_stack, 0
	.set .Lold_release.has_recursion, 0
	.set .Lold_release.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Function info:
; codeLenInByte = 24
; TotalNumSgprs: 32
; NumVgprs: 2
; ScratchSize: 0
; MemoryBound: 0
	.text
	.p2align	2                               ; -- Begin function old_arrive
	.type	old_arrive,@function
old_arrive:                             ; @old_arrive
; %bb.0:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v1, 1
	s_waitcnt_vscnt null, 0x0
	ds_add_rtn_u32 v0, v0, v1
	s_waitcnt lgkmcnt(0)
	buffer_gl0_inv
	s_setpc_b64 s[30:31]
.Lfunc_end2:
	.size	old_arrive, .Lfunc_end2-old_arrive
                                        ; -- End function
	.set .Lold_arrive.num_vgpr, 2
	.set .Lold_arrive.num_agpr, 0
	.set .Lold_arrive.numbered_sgpr, 32
	.set .Lold_arrive.num_named_barrier, 0
	.set .Lold_arrive.private_seg_size, 0
	.set .Lold_arrive.uses_vcc, 0
	.set .Lold_arrive.uses_flat_scratch, 0
	.set .Lold_arrive.has_dyn_sized_stack, 0
	.set .Lold_arrive.has_recursion, 0
	.set .Lold_arrive.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Function info:
; codeLenInByte = 36
; TotalNumSgprs: 32
; NumVgprs: 2
; ScratchSize: 0
; MemoryBound: 0
	.text
	.p2align	2                               ; -- Begin function local_acquire
	.type	local_acquire,@function
local_acquire:                          ; @local_acquire
; %bb.0:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	ds_load_b32 v0, v0
	s_waitcnt lgkmcnt(0)
	s_setpc_b64 s[30:31]
.Lfunc_end3:
	.size	local_acquire, .Lfunc_end3-local_acquire
                                        ; -- End function
	.set .Llocal_acquire.num_vgpr, 1
	.set .Llocal_acquire.num_agpr, 0
	.set .Llocal_acquire.numbered_sgpr, 32
	.set .Llocal_acquire.num_named_barrier, 0
	.set .Llocal_acquire.private_seg_size, 0
	.set .Llocal_acquire.uses_vcc, 0
	.set .Llocal_acquire.uses_flat_scratch, 0
	.set .Llocal_acquire.has_dyn_sized_stack, 0
	.set .Llocal_acquire.has_recursion, 0
	.set .Llocal_acquire.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Function info:
; codeLenInByte = 20
; TotalNumSgprs: 32
; NumVgprs: 1
; ScratchSize: 0
; MemoryBound: 0
	.text
	.p2align	2                               ; -- Begin function local_release
	.type	local_release,@function
local_release:                          ; @local_release
; %bb.0:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	ds_store_b32 v0, v1
	s_waitcnt lgkmcnt(0)
	s_setpc_b64 s[30:31]
.Lfunc_end4:
	.size	local_release, .Lfunc_end4-local_release
                                        ; -- End function
	.set .Llocal_release.num_vgpr, 2
	.set .Llocal_release.num_agpr, 0
	.set .Llocal_release.numbered_sgpr, 32
	.set .Llocal_release.num_named_barrier, 0
	.set .Llocal_release.private_seg_size, 0
	.set .Llocal_release.uses_vcc, 0
	.set .Llocal_release.uses_flat_scratch, 0
	.set .Llocal_release.has_dyn_sized_stack, 0
	.set .Llocal_release.has_recursion, 0
	.set .Llocal_release.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Function info:
; codeLenInByte = 20
; TotalNumSgprs: 32
; NumVgprs: 2
; ScratchSize: 0
; MemoryBound: 0
	.text
	.p2align	2                               ; -- Begin function local_arrive
	.type	local_arrive,@function
local_arrive:                           ; @local_arrive
; %bb.0:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v1, 1
	ds_add_rtn_u32 v0, v0, v1
	s_waitcnt lgkmcnt(0)
	s_setpc_b64 s[30:31]
.Lfunc_end5:
	.size	local_arrive, .Lfunc_end5-local_arrive
                                        ; -- End function
	.set .Llocal_arrive.num_vgpr, 2
	.set .Llocal_arrive.num_agpr, 0
	.set .Llocal_arrive.numbered_sgpr, 32
	.set .Llocal_arrive.num_named_barrier, 0
	.set .Llocal_arrive.private_seg_size, 0
	.set .Llocal_arrive.uses_vcc, 0
	.set .Llocal_arrive.uses_flat_scratch, 0
	.set .Llocal_arrive.has_dyn_sized_stack, 0
	.set .Llocal_arrive.has_recursion, 0
	.set .Llocal_arrive.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Function info:
; codeLenInByte = 24
; TotalNumSgprs: 32
; NumVgprs: 2
; ScratchSize: 0
; MemoryBound: 0
	.text
	.p2align	2                               ; -- Begin function local_handoff
	.type	local_handoff,@function
local_handoff:                          ; @local_handoff
; %bb.0:
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	v_mov_b32_e32 v3, 1
	ds_store_b32 v1, v2
	s_waitcnt lgkmcnt(0)
	ds_add_rtn_u32 v0, v0, v3
	s_waitcnt lgkmcnt(0)
	ds_load_b32 v1, v1
	s_waitcnt lgkmcnt(0)
	v_add_nc_u32_e32 v0, v1, v0
	s_setpc_b64 s[30:31]
.Lfunc_end6:
	.size	local_handoff, .Lfunc_end6-local_handoff
                                        ; -- End function
	.set .Llocal_handoff.num_vgpr, 4
	.set .Llocal_handoff.num_agpr, 0
	.set .Llocal_handoff.numbered_sgpr, 32
	.set .Llocal_handoff.num_named_barrier, 0
	.set .Llocal_handoff.private_seg_size, 0
	.set .Llocal_handoff.uses_vcc, 0
	.set .Llocal_handoff.uses_flat_scratch, 0
	.set .Llocal_handoff.has_dyn_sized_stack, 0
	.set .Llocal_handoff.has_recursion, 0
	.set .Llocal_handoff.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Function info:
; codeLenInByte = 52
; TotalNumSgprs: 32
; NumVgprs: 4
; ScratchSize: 0
; MemoryBound: 0
	.text
	.protected	old_kernel              ; -- Begin function old_kernel
	.globl	old_kernel
	.p2align	8
	.type	old_kernel,@function
old_kernel:                             ; @old_kernel
; %bb.0:
	s_load_b128 s[0:3], s[0:1], 0x0
	v_dual_mov_b32 v4, 0 :: v_dual_lshlrev_b32 v1, 2, v0
	s_mov_b32 s4, exec_lo
                                        ; implicit-def: $vgpr5
	s_delay_alu instid0(SALU_CYCLE_1)
	v_mbcnt_lo_u32_b32 v3, s4, 0
	ds_store_b32 v1, v0
	s_waitcnt lgkmcnt(0)
	global_load_b32 v2, v1, s[2:3]
	s_mov_b32 s2, exec_lo
	v_cmpx_eq_u32_e32 0, v3
	s_cbranch_execz .LBB7_2
; %bb.1:
	s_bcnt1_i32_b32 s3, s4
	s_delay_alu instid0(SALU_CYCLE_1)
	v_mov_b32_e32 v5, s3
	s_waitcnt vmcnt(0)
	ds_add_rtn_u32 v5, v4, v5 offset:1024
.LBB7_2:
	s_or_b32 exec_lo, exec_lo, s2
	v_add_nc_u32_e32 v0, 1, v0
	s_mov_b32 s2, exec_lo
	s_waitcnt lgkmcnt(0)
	v_readfirstlane_b32 s3, v5
	s_mov_b32 s4, exec_lo
	v_and_b32_e32 v0, 0xff, v0
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v6, 2, v0
	ds_load_b32 v0, v4 offset:1024
	s_waitcnt vmcnt(0) lgkmcnt(0)
	buffer_gl0_inv
	ds_load_b32 v4, v6
	v_mbcnt_lo_u32_b32 v6, s2, 0
	s_delay_alu instid0(VALU_DEP_1)
	v_cmpx_eq_u32_e32 0, v6
	s_cbranch_execz .LBB7_4
; %bb.3:
	s_bcnt1_i32_b32 s2, s2
	s_delay_alu instid0(SALU_CYCLE_1)
	v_dual_mov_b32 v5, 0 :: v_dual_mov_b32 v6, s2
	s_waitcnt lgkmcnt(0)
	ds_add_u32 v5, v6 offset:1024
	s_waitcnt lgkmcnt(0)
	buffer_gl0_inv
.LBB7_4:
	s_or_b32 exec_lo, exec_lo, s4
	v_add3_u32 v2, s3, v3, v2
	s_waitcnt lgkmcnt(0)
	s_delay_alu instid0(VALU_DEP_1)
	v_add3_u32 v0, v2, v0, v4
	global_store_b32 v1, v0, s[0:1]
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel old_kernel
		.amdhsa_group_segment_fixed_size 1028
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 16
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 7
		.amdhsa_next_free_sgpr 5
		.amdhsa_reserve_vcc 0
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 1
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_inst_pref_size 2
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.text
.Lfunc_end7:
	.size	old_kernel, .Lfunc_end7-old_kernel
                                        ; -- End function
	.set old_kernel.num_vgpr, 7
	.set old_kernel.num_agpr, 0
	.set old_kernel.numbered_sgpr, 5
	.set old_kernel.num_named_barrier, 0
	.set old_kernel.private_seg_size, 0
	.set old_kernel.uses_vcc, 0
	.set old_kernel.uses_flat_scratch, 0
	.set old_kernel.has_dyn_sized_stack, 0
	.set old_kernel.has_recursion, 0
	.set old_kernel.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 256
; TotalNumSgprs: 5
; NumVgprs: 7
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 1028 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 0
; NumSGPRsForWavesPerEU: 5
; NumVGPRsForWavesPerEU: 7
; Occupancy: 16
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.text
	.protected	local_kernel            ; -- Begin function local_kernel
	.globl	local_kernel
	.p2align	8
	.type	local_kernel,@function
local_kernel:                           ; @local_kernel
; %bb.0:
	s_load_b128 s[0:3], s[0:1], 0x0
	v_dual_mov_b32 v4, 0 :: v_dual_lshlrev_b32 v1, 2, v0
	s_mov_b32 s4, exec_lo
                                        ; implicit-def: $vgpr5
	s_delay_alu instid0(SALU_CYCLE_1)
	v_mbcnt_lo_u32_b32 v3, s4, 0
	ds_store_b32 v1, v0
	s_waitcnt lgkmcnt(0)
	global_load_b32 v2, v1, s[2:3]
	s_mov_b32 s2, exec_lo
	v_cmpx_eq_u32_e32 0, v3
; %bb.1:
	s_bcnt1_i32_b32 s3, s4
	s_delay_alu instid0(SALU_CYCLE_1)
	v_mov_b32_e32 v5, s3
	ds_add_rtn_u32 v5, v4, v5 offset:1024
; %bb.2:
	s_or_b32 exec_lo, exec_lo, s2
	v_add_nc_u32_e32 v0, 1, v0
	s_mov_b32 s2, exec_lo
	s_waitcnt lgkmcnt(0)
	v_readfirstlane_b32 s3, v5
	s_mov_b32 s4, exec_lo
	v_and_b32_e32 v0, 0xff, v0
	s_delay_alu instid0(VALU_DEP_1)
	v_lshlrev_b32_e32 v6, 2, v0
	ds_load_b32 v0, v4 offset:1024
	s_waitcnt lgkmcnt(0)
	ds_load_b32 v4, v6
	v_mbcnt_lo_u32_b32 v6, s2, 0
	s_waitcnt lgkmcnt(0)
	s_delay_alu instid0(VALU_DEP_1)
	v_cmpx_eq_u32_e32 0, v6
; %bb.3:
	s_bcnt1_i32_b32 s2, s2
	s_delay_alu instid0(SALU_CYCLE_1)
	v_dual_mov_b32 v5, 0 :: v_dual_mov_b32 v6, s2
	ds_add_u32 v5, v6 offset:1024
; %bb.4:
	s_or_b32 exec_lo, exec_lo, s4
	s_waitcnt vmcnt(0)
	v_add3_u32 v2, s3, v3, v2
	s_delay_alu instid0(VALU_DEP_1)
	v_add3_u32 v0, v2, v0, v4
	global_store_b32 v1, v0, s[0:1]
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel local_kernel
		.amdhsa_group_segment_fixed_size 1028
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 16
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 7
		.amdhsa_next_free_sgpr 5
		.amdhsa_reserve_vcc 0
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 1
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_inst_pref_size 2
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.text
.Lfunc_end8:
	.size	local_kernel, .Lfunc_end8-local_kernel
                                        ; -- End function
	.set local_kernel.num_vgpr, 7
	.set local_kernel.num_agpr, 0
	.set local_kernel.numbered_sgpr, 5
	.set local_kernel.num_named_barrier, 0
	.set local_kernel.private_seg_size, 0
	.set local_kernel.uses_vcc, 0
	.set local_kernel.uses_flat_scratch, 0
	.set local_kernel.has_dyn_sized_stack, 0
	.set local_kernel.has_recursion, 0
	.set local_kernel.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 224
; TotalNumSgprs: 5
; NumVgprs: 7
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 1028 bytes/workgroup (compile time only)
; SGPRBlocks: 0
; VGPRBlocks: 0
; NumSGPRsForWavesPerEU: 5
; NumVGPRsForWavesPerEU: 7
; Occupancy: 16
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 0
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 0
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
	.text
	.p2alignl 7, 3214868480
	.fill 96, 4, 3214868480
	.section	.AMDGPU.gpr_maximums,"",@progbits
	.set amdgpu.max_num_vgpr, 4
	.set amdgpu.max_num_agpr, 0
	.set amdgpu.max_num_sgpr, 32
	.text
	.type	__hip_cuid_b61e5e8d606ed1b0,@object ; @__hip_cuid_b61e5e8d606ed1b0
	.section	.bss,"aw",@nobits
	.globl	__hip_cuid_b61e5e8d606ed1b0
__hip_cuid_b61e5e8d606ed1b0:
	.byte	0                               ; 0x0
	.size	__hip_cuid_b61e5e8d606ed1b0, 1

	.ident	"AMD clang version 22.0.0git (/srcdest/rocm-llvm f58b06dce1f9c15707c5f808fd002e18c2accf7e)"
	.section	".note.GNU-stack","",@progbits
	.addrsig
	.addrsig_sym old_acquire
	.addrsig_sym old_release
	.addrsig_sym old_arrive
	.addrsig_sym local_acquire
	.addrsig_sym local_release
	.addrsig_sym local_arrive
	.addrsig_sym local_handoff
	.addrsig_sym __hip_cuid_b61e5e8d606ed1b0
	.amdgpu_metadata
---
amdhsa.kernels:
  - .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
    .group_segment_fixed_size: 1028
    .kernarg_segment_align: 8
    .kernarg_segment_size: 16
    .max_flat_workgroup_size: 1024
    .name:           old_kernel
    .private_segment_fixed_size: 0
    .sgpr_count:     5
    .sgpr_spill_count: 0
    .symbol:         old_kernel.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     7
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
  - .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
    .group_segment_fixed_size: 1028
    .kernarg_segment_align: 8
    .kernarg_segment_size: 16
    .max_flat_workgroup_size: 1024
    .name:           local_kernel
    .private_segment_fixed_size: 0
    .sgpr_count:     5
    .sgpr_spill_count: 0
    .symbol:         local_kernel.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     7
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
amdhsa.target:   amdgcn-amd-amdhsa--gfx1151
amdhsa.version:
  - 1
  - 2
...

	.end_amdgpu_metadata
