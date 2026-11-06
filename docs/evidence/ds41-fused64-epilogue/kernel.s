
/home/llm-server/.cache/ds41-runs/ds41-fused64-epilogue/gfx1151.hsaco:	file format elf64-amdgpu

Disassembly of section .text:

0000000000048b00 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_>:
	s_load_b256 s[16:23], s[0:1], 0x20                         // 000000048B00: F40C0400 F8000020
	s_lshl_b32 s4, s2, 2                                       // 000000048B08: 84048202
	v_lshrrev_b32_e32 v4, 7, v0                                // 000000048B0C: 32080087
	s_ashr_i32 s5, s4, 31                                      // 000000048B10: 86059F04
	v_and_b32_e32 v3, 15, v0                                   // 000000048B14: 3606008F
	s_lshl_b64 s[4:5], s[4:5], 2                               // 000000048B18: 84848204
	s_load_b256 s[8:15], s[0:1], null                          // 000000048B1C: F40C0200 F8000000
	v_bfe_u32 v149, v0, 5, 2                                   // 000000048B24: D6100095 02090B00
	v_lshrrev_b32_e32 v6, 1, v0                                // 000000048B2C: 320C0081
	v_lshl_or_b32 v150, v4, 4, v3                              // 000000048B30: D6560096 040D0904
	s_delay_alu instid0(VALU_DEP_3)                            // 000000048B38: BF870003
	v_lshlrev_b32_e32 v5, 8, v149                              // 000000048B3C: 300B2A88
	v_lshlrev_b32_e32 v151, 7, v149                            // 000000048B40: 312F2A87
	s_waitcnt lgkmcnt(0)                                       // 000000048B44: BF89FC07
	s_add_i32 s3, s20, -1                                      // 000000048B48: 8103C114
	v_mad_i64_i32 v[1:2], null, v150, s20, 0                   // 000000048B4C: D6FF7C01 02002996
	s_min_i32 s24, s2, s3                                      // 000000048B54: 89180302
	s_add_u32 s4, s18, s4                                      // 000000048B58: 80040412
	s_addc_u32 s5, s19, s5                                     // 000000048B5C: 82050513
	s_ashr_i32 s3, s2, 31                                      // 000000048B60: 86039F02
	s_load_b64 s[6:7], s[4:5], null                            // 000000048B64: F4040182 F8000000
	s_lshl_b64 s[18:19], s[2:3], 2                             // 000000048B6C: 84928202
	v_lshlrev_b64 v[1:2], 10, v[1:2]                           // 000000048B70: D73C0001 0002028A
	s_waitcnt lgkmcnt(0)                                       // 000000048B78: BF89FC07
	s_sub_i32 s4, s7, s6                                       // 000000048B7C: 81840607
	s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)// 000000048B80: BF870499
	s_max_i32 s5, s4, -1                                       // 000000048B84: 8A05C104
	s_add_i32 s5, s5, 1                                        // 000000048B88: 81058105
	s_add_u32 s26, s16, s18                                    // 000000048B8C: 801A1210
	s_addc_u32 s27, s17, s19                                   // 000000048B90: 821B1311
	s_ashr_i32 s25, s24, 31                                    // 000000048B94: 86199F18
	s_delay_alu instid0(SALU_CYCLE_1) | instskip(SKIP_4) | instid1(VALU_DEP_1)// 000000048B98: BF8700D9
	s_lshl_b64 s[16:17], s[24:25], 10                          // 000000048B9C: 84908A18
	s_lshl_b64 s[24:25], s[2:3], 11                            // 000000048BA0: 84988B02
	s_add_u32 s4, s10, s16                                     // 000000048BA4: 8004100A
	s_addc_u32 s7, s11, s17                                    // 000000048BA8: 8207110B
	v_add_co_u32 v1, vcc_lo, s4, v1                            // 000000048BAC: D7006A01 00020204
	v_add_co_ci_u32_e64 v2, null, s7, v2, vcc_lo               // 000000048BB4: D5207C02 01AA0407
	s_load_b128 s[16:19], s[0:1], 0x40                         // 000000048BBC: F4080400 F8000040
	v_add_co_u32 v1, vcc_lo, v1, v5                            // 000000048BC4: D7006A01 00020B01
	s_delay_alu instid0(VALU_DEP_1)                            // 000000048BCC: BF870001
	v_add_co_ci_u32_e64 v2, null, 0, v2, vcc_lo                // 000000048BD0: D5207C02 01AA0480
	v_lshlrev_b32_e32 v5, 2, v150                              // 000000048BD8: 300B2C82
	s_clause 0xf                                               // 000000048BDC: BF85000F
	global_load_b128 v[36:39], v[1:2], off offset:48           // 000000048BE0: DC5E0030 247C0001
	global_load_b128 v[32:35], v[1:2], off offset:32           // 000000048BE8: DC5E0020 207C0001
	global_load_b128 v[44:47], v[1:2], off offset:16           // 000000048BF0: DC5E0010 2C7C0001
	global_load_b128 v[40:43], v[1:2], off                     // 000000048BF8: DC5E0000 287C0001
	global_load_b128 v[52:55], v[1:2], off offset:112          // 000000048C00: DC5E0070 347C0001
	global_load_b128 v[48:51], v[1:2], off offset:96           // 000000048C08: DC5E0060 307C0001
	global_load_b128 v[60:63], v[1:2], off offset:80           // 000000048C10: DC5E0050 3C7C0001
	global_load_b128 v[56:59], v[1:2], off offset:64           // 000000048C18: DC5E0040 387C0001
	global_load_b128 v[68:71], v[1:2], off offset:176          // 000000048C20: DC5E00B0 447C0001
	global_load_b128 v[64:67], v[1:2], off offset:160          // 000000048C28: DC5E00A0 407C0001
	global_load_b128 v[76:79], v[1:2], off offset:144          // 000000048C30: DC5E0090 4C7C0001
	global_load_b128 v[72:75], v[1:2], off offset:128          // 000000048C38: DC5E0080 487C0001
	global_load_b128 v[84:87], v[1:2], off offset:240          // 000000048C40: DC5E00F0 547C0001
	global_load_b128 v[80:83], v[1:2], off offset:224          // 000000048C48: DC5E00E0 507C0001
	global_load_b128 v[92:95], v[1:2], off offset:208          // 000000048C50: DC5E00D0 5C7C0001
	global_load_b128 v[88:91], v[1:2], off offset:192          // 000000048C58: DC5E00C0 587C0001
	s_waitcnt lgkmcnt(0)                                       // 000000048C60: BF89FC07
	global_load_b32 v5, v5, s[16:17]                           // 000000048C64: DC520000 05100005
	s_load_b32 s0, s[26:27], null                              // 000000048C6C: F400000D F8000000
	s_min_u32 s16, s5, 0x80                                    // 000000048C74: 8990FF05 00000080
	s_waitcnt lgkmcnt(0)                                       // 000000048C7C: BF89FC07
	v_med3_i32 v1, s0, 0, 0x200                                // 000000048C80: D6200001 03FD0000 00000200
	s_delay_alu instid0(VALU_DEP_1)                            // 000000048C8C: BF870001
	v_readfirstlane_b32 s0, v1                                 // 000000048C90: 7E000501
	s_add_i32 s17, s16, s0                                     // 000000048C94: 81110010
	s_add_u32 s10, s14, s24                                    // 000000048C98: 800A180E
	s_addc_u32 s11, s15, s25                                   // 000000048C9C: 820B190F
	s_cmp_lg_u32 s17, 0                                        // 000000048CA0: BF078011
	s_cselect_b32 s4, -1, 0                                    // 000000048CA4: 980480C1
	s_cmp_eq_u32 s17, 0                                        // 000000048CA8: BF068011
	s_cbranch_scc1 132                                         // 000000048CAC: BFA20084 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x3c0>
	v_mov_b32_e32 v136, 0                                      // 000000048CB0: 7F100280
	v_cmp_gt_u32_e32 vcc_lo, s17, v3                           // 000000048CB4: 7C980611
	v_mov_b16_e64 v148.l, 0                                    // 000000048CB8: D59C0094 00000080
	s_delay_alu instid0(VALU_DEP_3)                            // 000000048CC0: BF870003
	v_mov_b32_e32 v137, v136                                   // 000000048CC4: 7F120388
	v_mov_b32_e32 v138, v136                                   // 000000048CC8: 7F140388
	v_mov_b32_e32 v139, v136                                   // 000000048CCC: 7F160388
	s_and_saveexec_b32 s7, vcc_lo                              // 000000048CD0: BE87206A
	s_cbranch_execz 54                                         // 000000048CD4: BFA50036 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x2b0>
	v_cmp_le_u32_e64 s0, s5, v3                                // 000000048CD8: D44B0000 00020605
	s_and_saveexec_b32 s1, s0                                  // 000000048CE0: BE812000
	s_delay_alu instid0(SALU_CYCLE_1)                          // 000000048CE4: BF870009
	s_xor_b32 s0, exec_lo, s1                                  // 000000048CE8: 8D00017E
	s_cbranch_execz 5                                          // 000000048CEC: BFA50005 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x204>
	v_subrev_nc_u32_e32 v1, s16, v3                            // 000000048CF0: 4E020610
	s_delay_alu instid0(VALU_DEP_1)                            // 000000048CF4: BF870001
	v_lshlrev_b32_e32 v1, 2, v1                                // 000000048CF8: 30020282
	global_load_b32 v1, v1, s[10:11]                           // 000000048CFC: DC520000 010A0001
	s_and_not1_saveexec_b32 s0, s0                             // 000000048D04: BE803000
	s_cbranch_execz 2                                          // 000000048D08: BFA50002 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x214>
	s_waitcnt vmcnt(0)                                         // 000000048D0C: BF8903F7
	v_add_nc_u32_e32 v1, s6, v3                                // 000000048D10: 4A020606
	s_or_b32 exec_lo, exec_lo, s0                              // 000000048D14: 8C7E007E
	v_mov_b32_e32 v136, 0                                      // 000000048D18: 7F100280
	s_waitcnt vmcnt(0)                                         // 000000048D1C: BF8903F7
	s_delay_alu instid0(VALU_DEP_2)                            // 000000048D20: BF870002
	v_cmp_lt_i32_e64 s0, -1, v1                                // 000000048D24: D4410000 000202C1
	v_cmp_gt_i32_e64 s1, s21, v1                               // 000000048D2C: D4440001 00020215
	v_mov_b16_e64 v148.l, 0                                    // 000000048D34: D59C0094 00000080
	v_mov_b32_e32 v137, v136                                   // 000000048D3C: 7F120388
	v_mov_b32_e32 v138, v136                                   // 000000048D40: 7F140388
	v_mov_b32_e32 v139, v136                                   // 000000048D44: 7F160388
	s_and_b32 s0, s0, s1                                       // 000000048D48: 8B000100
	s_delay_alu instid0(SALU_CYCLE_1)                          // 000000048D4C: BF870009
	s_and_saveexec_b32 s1, s0                                  // 000000048D50: BE812000
	s_cbranch_execz 21                                         // 000000048D54: BFA50015 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x2ac>
	v_dual_mov_b32 v2, v136 :: v_dual_and_b32 v7, 0xf8, v6     // 000000048D58: CA240188 02060CFF 000000F8
	v_mov_b16_e64 v148.l, 1                                    // 000000048D64: D59C0094 00000081
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_3)// 000000048D6C: BF870192
	v_lshlrev_b64 v[1:2], 10, v[1:2]                           // 000000048D70: D73C0001 0002028A
	v_lshlrev_b32_e32 v7, 1, v7                                // 000000048D78: 300E0E81
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000048D7C: BF870092
	v_add_co_u32 v1, s0, s12, v1                               // 000000048D80: D7000001 0002020C
	v_add_co_ci_u32_e64 v2, null, s13, v2, s0                  // 000000048D88: D5207C02 0002040D
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000048D90: BF870092
	v_add_co_u32 v1, s0, v1, v7                                // 000000048D94: D7000001 00020F01
	v_add_co_ci_u32_e64 v2, null, 0, v2, s0                    // 000000048D9C: D5207C02 00020480
	global_load_b128 v[136:139], v[1:2], off                   // 000000048DA4: DC5E0000 887C0001
	s_or_b32 exec_lo, exec_lo, s1                              // 000000048DAC: 8C7E017E
	s_delay_alu instid0(SALU_CYCLE_1)                          // 000000048DB0: BF870009
	s_or_b32 exec_lo, exec_lo, s7                              // 000000048DB4: 8C7E077E
	v_dual_mov_b32 v143, 0 :: v_dual_mov_b32 v142, 0           // 000000048DB8: CA100080 8F8E0080
	v_dual_mov_b32 v141, 0 :: v_dual_mov_b32 v140, 0           // 000000048DC0: CA100080 8D8C0080
	s_mov_b32 s1, exec_lo                                      // 000000048DC8: BE81007E
	v_cmpx_gt_u32_e32 0x200, v0                                // 000000048DCC: 7D9800FF 00000200
	s_cbranch_execz 55                                         // 000000048DD4: BFA50037 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x3b4>
	v_dual_mov_b32 v143, 0 :: v_dual_mov_b32 v142, 0           // 000000048DD8: CA100080 8F8E0080
	v_dual_mov_b32 v141, 0 :: v_dual_mov_b32 v140, 0           // 000000048DE0: CA100080 8D8C0080
	s_and_saveexec_b32 s7, vcc_lo                              // 000000048DE8: BE87206A
	s_cbranch_execz 47                                         // 000000048DEC: BFA5002F <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x3ac>
	s_mov_b32 s0, exec_lo                                      // 000000048DF0: BE80007E
	v_cmpx_le_u32_e64 s5, v3                                   // 000000048DF4: D4CB007E 00020605
	s_xor_b32 s0, exec_lo, s0                                  // 000000048DFC: 8D00007E
	s_cbranch_execz 5                                          // 000000048E00: BFA50005 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x318>
	v_subrev_nc_u32_e32 v1, s16, v3                            // 000000048E04: 4E020610
	s_delay_alu instid0(VALU_DEP_1)                            // 000000048E08: BF870001
	v_lshlrev_b32_e32 v1, 2, v1                                // 000000048E0C: 30020282
	global_load_b32 v1, v1, s[10:11]                           // 000000048E10: DC520000 010A0001
	s_and_not1_saveexec_b32 s0, s0                             // 000000048E18: BE803000
	s_cbranch_execz 2                                          // 000000048E1C: BFA50002 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x328>
	s_waitcnt vmcnt(0)                                         // 000000048E20: BF8903F7
	v_add_nc_u32_e32 v1, s6, v3                                // 000000048E24: 4A020606
	s_or_b32 exec_lo, exec_lo, s0                              // 000000048E28: 8C7E007E
	s_waitcnt vmcnt(0)                                         // 000000048E2C: BF8903F7
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_4) | instid1(SALU_CYCLE_1)// 000000048E30: BF8704D1
	v_cmp_lt_i32_e32 vcc_lo, -1, v1                            // 000000048E34: 7C8202C1
	v_cmp_gt_i32_e64 s0, s21, v1                               // 000000048E38: D4440000 00020215
	v_dual_mov_b32 v143, 0 :: v_dual_mov_b32 v142, 0           // 000000048E40: CA100080 8F8E0080
	v_dual_mov_b32 v141, 0 :: v_dual_mov_b32 v140, 0           // 000000048E48: CA100080 8D8C0080
	s_and_b32 s5, vcc_lo, s0                                   // 000000048E50: 8B05006A
	s_and_saveexec_b32 s0, s5                                  // 000000048E54: BE802005
	s_cbranch_execz 19                                         // 000000048E58: BFA50013 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x3a8>
	v_dual_mov_b32 v2, 0 :: v_dual_and_b32 v7, 0xf8, v6        // 000000048E5C: CA240080 02060CFF 000000F8
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_2)// 000000048E68: BF870111
	v_lshlrev_b64 v[1:2], 10, v[1:2]                           // 000000048E6C: D73C0001 0002028A
	v_lshlrev_b32_e32 v7, 1, v7                                // 000000048E74: 300E0E81
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000048E78: BF870092
	v_add_co_u32 v1, vcc_lo, s12, v1                           // 000000048E7C: D7006A01 0002020C
	v_add_co_ci_u32_e64 v2, null, s13, v2, vcc_lo              // 000000048E84: D5207C02 01AA040D
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000048E8C: BF870092
	v_add_co_u32 v1, vcc_lo, v1, v7                            // 000000048E90: D7006A01 00020F01
	v_add_co_ci_u32_e64 v2, null, 0, v2, vcc_lo                // 000000048E98: D5207C02 01AA0480
	global_load_b128 v[140:143], v[1:2], off offset:512        // 000000048EA0: DC5E0200 8C7C0001
	s_or_b32 exec_lo, exec_lo, s0                              // 000000048EA8: 8C7E007E
	s_delay_alu instid0(SALU_CYCLE_1)                          // 000000048EAC: BF870009
	s_or_b32 exec_lo, exec_lo, s7                              // 000000048EB0: 8C7E077E
	s_delay_alu instid0(SALU_CYCLE_1)                          // 000000048EB4: BF870009
	s_or_b32 exec_lo, exec_lo, s1                              // 000000048EB8: 8C7E017E
	s_branch 0                                                 // 000000048EBC: BFA00000 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x3c0>
	v_and_b32_e32 v2, 31, v0                                   // 000000048EC0: 3604009F
	v_lshrrev_b32_e32 v1, 5, v0                                // 000000048EC4: 32020085
	v_bfe_u32 v152, v0, 4, 1                                   // 000000048EC8: D6100098 02050900
	s_cmp_lt_i32 s2, s20                                       // 000000048ED0: BF041402
	s_mov_b32 s15, 1                                           // 000000048ED4: BE8F0081
	v_cmp_gt_u32_e64 s0, 16, v2                                // 000000048ED8: D44C0000 00020490
	s_cselect_b32 s14, -1, 0                                   // 000000048EE0: 980E80C1
	s_and_not1_b32 vcc_lo, exec_lo, s4                         // 000000048EE4: 916A047E
	s_cbranch_vccnz 904                                        // 000000048EE8: BFA40388 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x120c>
	v_mov_b32_e32 v7, 0x5040100                                // 000000048EEC: 7E0E02FF 05040100
	s_waitcnt vmcnt(0)                                         // 000000048EF4: BF8903F7
	v_dual_mul_f32 v171, 0x3fb8aa3b, v5 :: v_dual_mov_b32 v128, 0// 000000048EF8: C8D00AFF AB800080 3FB8AA3B
	v_dual_mov_b32 v170, 1.0 :: v_dual_and_b32 v5, 0xf8, v6    // 000000048F04: CA2400F2 AA040CFF 000000F8
	v_lshl_add_u32 v2, v2, 5, 0xa100                           // 000000048F10: D6460002 03FD0B02 0000A100
	s_movk_i32 s1, 0x410                                       // 000000048F1C: B0010410
	v_lshlrev_b32_e32 v6, 1, v3                                // 000000048F20: 300C0681
	v_cndmask_b32_e64 v153, 0x1000504, v7, s0                  // 000000048F24: D5010099 00020EFF 01000504
	v_lshlrev_b32_e32 v7, 1, v5                                // 000000048F30: 300E0A81
	v_mad_u32_u24 v8, v3, s1, 0x6000                           // 000000048F34: D60B0008 03FC0303 00006000
	v_lshl_add_u32 v158, v1, 10, v2                            // 000000048F40: D646009E 04091501
	v_lshl_add_u32 v2, v4, 12, v2                              // 000000048F48: D6460002 04091904
	v_mul_u32_u24_e32 v4, 24, v5                               // 000000048F50: 16080A98
	v_or_b32_e32 v5, 0x100, v5                                 // 000000048F54: 380A0AFF 00000100
	v_add_co_u32 v155, s1, s12, v7                             // 000000048F5C: D700019B 00020E0C
	v_add_nc_u32_e32 v160, v8, v7                              // 000000048F64: 4B400F08
	v_add_nc_u32_e32 v7, 1, v1                                 // 000000048F68: 4A0E0281
	v_lshl_or_b32 v161, v4, 1, v6                              // 000000048F6C: D65600A1 04190304
	v_add_nc_u32_e32 v1, -1, v1                                // 000000048F74: 4A0202C1
	v_mul_u32_u24_e32 v4, 24, v5                               // 000000048F78: 16080A98
	v_add_co_ci_u32_e64 v156, null, s13, 0, s1                 // 000000048F7C: D5207C9C 0005000D
	v_mad_u32_u24 v9, v3, 46, v6                               // 000000048F84: D60B0009 04195D03
	v_mul_u32_u24_e32 v10, 0x1800, v149                        // 000000048F8C: 16152AFF 00001800
	v_cmp_lt_u32_e64 s1, 0x1ff, v0                             // 000000048F94: D4490001 000200FF 000001FF
	v_cmp_gt_u32_e64 s4, 16, v0                                // 000000048FA0: D44C0004 00020090
	v_cmp_gt_u32_e64 s5, 0x200, v0                             // 000000048FA8: D44C0005 000200FF 00000200
	v_and_b32_e32 v0, 3, v7                                    // 000000048FB4: 36000E83
	v_xor_b32_e32 v5, 2, v149                                  // 000000048FB8: 3A0B2A82
	v_lshl_or_b32 v162, v4, 1, v6                              // 000000048FBC: D65600A2 04190304
	v_or_b32_e32 v163, 16, v3                                  // 000000048FC4: 39460690
	v_dual_mov_b32 v4, v128 :: v_dual_and_b32 v1, 3, v1        // 000000048FC8: CA240180 04000283
	v_or_b32_e32 v154, 0xe100, v6                              // 000000048FD0: 39340CFF 0000E100
	v_lshl_add_u32 v157, v151, 1, v8                           // 000000048FD8: D646009D 04210397
	v_or_b32_e32 v159, v9, v10                                 // 000000048FE0: 393E1509
	v_lshl_add_u32 v165, v5, 10, v2                            // 000000048FE4: D64600A5 04091505
	v_lshl_or_b32 v167, v152, 1, 0xe100                        // 000000048FEC: D65600A7 03FD0398 0000E100
	v_subrev_nc_u32_e32 v168, s16, v163                        // 000000048FF8: 4F514610
	v_dual_mov_b32 v8, 0 :: v_dual_add_nc_u32 v169, s6, v163   // 000000048FFC: CA200080 08A94606
	v_dual_mov_b32 v3, v128 :: v_dual_mov_b32 v16, 0           // 000000049004: CA100180 03100080
	v_dual_mov_b32 v5, v128 :: v_dual_mov_b32 v24, 0           // 00000004900C: CA100180 05180080
	v_mov_b32_e32 v6, v128                                     // 000000049014: 7E0C0380
	v_lshl_add_u32 v166, v1, 10, v2                            // 000000049018: D64600A6 04091501
	v_mov_b32_e32 v1, v128                                     // 000000049020: 7E020380
	v_lshl_add_u32 v164, v0, 10, v2                            // 000000049024: D64600A4 04091500
	v_mov_b32_e32 v0, 0                                        // 00000004902C: 7E000280
	v_mov_b32_e32 v2, v128                                     // 000000049030: 7E040380
	v_dual_mov_b32 v7, v128 :: v_dual_mov_b32 v96, 0           // 000000049034: CA100180 07600080
	v_dual_mov_b32 v9, v128 :: v_dual_mov_b32 v104, 0          // 00000004903C: CA100180 09680080
	v_mov_b32_e32 v10, v128                                    // 000000049044: 7E140380
	v_dual_mov_b32 v11, v128 :: v_dual_mov_b32 v112, 0         // 000000049048: CA100180 0B700080
	v_mov_b32_e32 v12, v128                                    // 000000049050: 7E180380
	v_dual_mov_b32 v13, v128 :: v_dual_mov_b32 v120, 0         // 000000049054: CA100180 0D780080
	v_mov_b32_e32 v14, v128                                    // 00000004905C: 7E1C0380
	v_mov_b32_e32 v15, v128                                    // 000000049060: 7E1E0380
	v_mov_b32_e32 v17, v128                                    // 000000049064: 7E220380
	v_mov_b32_e32 v18, v128                                    // 000000049068: 7E240380
	v_mov_b32_e32 v19, v128                                    // 00000004906C: 7E260380
	v_mov_b32_e32 v20, v128                                    // 000000049070: 7E280380
	v_mov_b32_e32 v21, v128                                    // 000000049074: 7E2A0380
	v_mov_b32_e32 v22, v128                                    // 000000049078: 7E2C0380
	v_mov_b32_e32 v23, v128                                    // 00000004907C: 7E2E0380
	v_mov_b32_e32 v25, v128                                    // 000000049080: 7E320380
	v_mov_b32_e32 v26, v128                                    // 000000049084: 7E340380
	v_mov_b32_e32 v27, v128                                    // 000000049088: 7E360380
	v_mov_b32_e32 v28, v128                                    // 00000004908C: 7E380380
	v_mov_b32_e32 v29, v128                                    // 000000049090: 7E3A0380
	v_mov_b32_e32 v30, v128                                    // 000000049094: 7E3C0380
	v_mov_b32_e32 v31, v128                                    // 000000049098: 7E3E0380
	v_mov_b32_e32 v97, v128                                    // 00000004909C: 7EC20380
	v_mov_b32_e32 v98, v128                                    // 0000000490A0: 7EC40380
	v_mov_b32_e32 v99, v128                                    // 0000000490A4: 7EC60380
	v_mov_b32_e32 v100, v128                                   // 0000000490A8: 7EC80380
	v_mov_b32_e32 v101, v128                                   // 0000000490AC: 7ECA0380
	v_mov_b32_e32 v102, v128                                   // 0000000490B0: 7ECC0380
	v_mov_b32_e32 v103, v128                                   // 0000000490B4: 7ECE0380
	v_mov_b32_e32 v105, v128                                   // 0000000490B8: 7ED20380
	v_mov_b32_e32 v106, v128                                   // 0000000490BC: 7ED40380
	v_mov_b32_e32 v107, v128                                   // 0000000490C0: 7ED60380
	v_mov_b32_e32 v108, v128                                   // 0000000490C4: 7ED80380
	v_mov_b32_e32 v109, v128                                   // 0000000490C8: 7EDA0380
	v_mov_b32_e32 v110, v128                                   // 0000000490CC: 7EDC0380
	v_mov_b32_e32 v111, v128                                   // 0000000490D0: 7EDE0380
	v_mov_b32_e32 v113, v128                                   // 0000000490D4: 7EE20380
	v_mov_b32_e32 v114, v128                                   // 0000000490D8: 7EE40380
	v_mov_b32_e32 v115, v128                                   // 0000000490DC: 7EE60380
	v_mov_b32_e32 v116, v128                                   // 0000000490E0: 7EE80380
	v_mov_b32_e32 v117, v128                                   // 0000000490E4: 7EEA0380
	v_mov_b32_e32 v118, v128                                   // 0000000490E8: 7EEC0380
	v_mov_b32_e32 v119, v128                                   // 0000000490EC: 7EEE0380
	v_mov_b32_e32 v121, v128                                   // 0000000490F0: 7EF20380
	v_mov_b32_e32 v122, v128                                   // 0000000490F4: 7EF40380
	v_mov_b32_e32 v123, v128                                   // 0000000490F8: 7EF60380
	v_mov_b32_e32 v124, v128                                   // 0000000490FC: 7EF80380
	v_mov_b32_e32 v125, v128                                   // 000000049100: 7EFA0380
	v_mov_b32_e32 v126, v128                                   // 000000049104: 7EFC0380
	v_mov_b32_e32 v127, v128                                   // 000000049108: 7EFE0380
	s_add_i32 s7, s17, 15                                      // 00000004910C: 81078F11
	s_mov_b32 s13, 0                                           // 000000049110: BE8D0080
	s_lshr_b32 s20, s7, 4                                      // 000000049114: 85148407
	s_and_b32 s12, s7, -16                                     // 000000049118: 8B0CD007
	s_mov_b32 s23, 0x76543210                                  // 00000004911C: BE9700FF 76543210
	s_waitcnt lgkmcnt(0)                                       // 000000049124: BF89FC07
	s_barrier                                                  // 000000049128: BFBD0000
	s_waitcnt vmcnt(0)                                         // 00000004912C: BF8903F7
	ds_store_b128 v160, v[136:139]                             // 000000049130: DB7C0000 000088A0
	s_and_saveexec_b32 s6, s4                                  // 000000049138: BE862004
	ds_store_b16 v154, v148                                    // 00000004913C: D87C0000 0000949A
	s_or_b32 exec_lo, exec_lo, s6                              // 000000049144: 8C7E067E
	ds_store_b16 v161, v136                                    // 000000049148: D87C0000 000088A1
	ds_store_b16_d16_hi v161, v136 offset:48                   // 000000049150: DA840030 000088A1
	ds_store_b16 v161, v137 offset:96                          // 000000049158: D87C0060 000089A1
	ds_store_b16_d16_hi v161, v137 offset:144                  // 000000049160: DA840090 000089A1
	ds_store_b16 v161, v138 offset:192                         // 000000049168: D87C00C0 00008AA1
	ds_store_b16_d16_hi v161, v138 offset:240                  // 000000049170: DA8400F0 00008AA1
	ds_store_b16 v161, v139 offset:288                         // 000000049178: D87C0120 00008BA1
	ds_store_b16_d16_hi v161, v139 offset:336                  // 000000049180: DA840150 00008BA1
	s_and_saveexec_b32 s6, s5                                  // 000000049188: BE862005
	s_cbranch_execz 18                                         // 00000004918C: BFA50012 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x6d8>
	ds_store_b16 v162, v140                                    // 000000049190: D87C0000 00008CA2
	ds_store_b16_d16_hi v162, v140 offset:48                   // 000000049198: DA840030 00008CA2
	ds_store_b128 v160, v[140:143] offset:512                  // 0000000491A0: DB7C0200 00008CA0
	ds_store_b16 v161, v141 offset:12384                       // 0000000491A8: D87C3060 00008DA1
	ds_store_b16_d16_hi v161, v141 offset:12432                // 0000000491B0: DA843090 00008DA1
	ds_store_b16 v161, v142 offset:12480                       // 0000000491B8: D87C30C0 00008EA1
	ds_store_b16_d16_hi v161, v142 offset:12528                // 0000000491C0: DA8430F0 00008EA1
	ds_store_b16 v161, v143 offset:12576                       // 0000000491C8: D87C3120 00008FA1
	ds_store_b16_d16_hi v161, v143 offset:12624                // 0000000491D0: DA843150 00008FA1
	s_or_b32 exec_lo, exec_lo, s6                              // 0000000491D8: 8C7E067E
	s_cmp_ge_u32 s15, s20                                      // 0000000491DC: BF09140F
	s_waitcnt lgkmcnt(0)                                       // 0000000491E0: BF89FC07
	s_barrier                                                  // 0000000491E4: BFBD0000
	s_cbranch_scc1 127                                         // 0000000491E8: BFA2007F <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x8e8>
	v_dual_mov_b32 v131, v128 :: v_dual_add_nc_u32 v134, s13, v163// 0000000491EC: CA200180 8387460D
	v_mov_b32_e32 v129, v128                                   // 0000000491F4: 7F020380
	v_mov_b32_e32 v130, v128                                   // 0000000491F8: 7F040380
	v_mov_b16_e64 v148.l, 0                                    // 0000000491FC: D59C0094 00000080
	s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_3)// 000000049204: BF870194
	v_dual_mov_b32 v139, v131 :: v_dual_mov_b32 v136, v128     // 000000049208: CA100183 8B880180
	v_dual_mov_b32 v137, v129 :: v_dual_mov_b32 v138, v130     // 000000049210: CA100181 898A0182
	s_mov_b32 s24, exec_lo                                     // 000000049218: BE98007E
	v_cmp_le_u32_e32 vcc_lo, s17, v134                         // 00000004921C: 7C970C11
	v_cmpx_gt_u32_e64 s17, v134                                // 000000049220: D4CC007E 00030C11
	s_cbranch_execz 54                                         // 000000049228: BFA50036 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x804>
	s_mov_b32 s7, exec_lo                                      // 00000004922C: BE87007E
	v_cmpx_le_u32_e64 s16, v134                                // 000000049230: D4CB007E 00030C10
	s_xor_b32 s7, exec_lo, s7                                  // 000000049238: 8D07077E
	s_cbranch_execz 12                                         // 00000004923C: BFA5000C <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x770>
	v_dual_mov_b32 v130, v128 :: v_dual_add_nc_u32 v129, s13, v168// 000000049240: CA200180 8281500D
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049248: BF870091
	v_lshlrev_b64 v[129:130], 2, v[129:130]                    // 00000004924C: D73C0081 00030282
	v_add_co_u32 v129, s6, s10, v129                           // 000000049254: D7000681 0003020A
	s_delay_alu instid0(VALU_DEP_1)                            // 00000004925C: BF870001
	v_add_co_ci_u32_e64 v130, null, s11, v130, s6              // 000000049260: D5207C82 001B040B
	global_load_b32 v132, v[129:130], off                      // 000000049268: DC520000 847C0081
	s_and_not1_saveexec_b32 s6, s7                             // 000000049270: BE863007
	s_cbranch_execz 2                                          // 000000049274: BFA50002 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x780>
	s_waitcnt vmcnt(0)                                         // 000000049278: BF8903F7
	v_add_nc_u32_e32 v132, s13, v169                           // 00000004927C: 4B09520D
	s_or_b32 exec_lo, exec_lo, s6                              // 000000049280: 8C7E067E
	v_mov_b32_e32 v131, v128                                   // 000000049284: 7F060380
	v_mov_b32_e32 v129, v128                                   // 000000049288: 7F020380
	v_mov_b32_e32 v130, v128                                   // 00000004928C: 7F040380
	s_waitcnt vmcnt(0)                                         // 000000049290: BF8903F7
	v_cmp_lt_i32_e64 s6, -1, v132                              // 000000049294: D4410006 000308C1
	v_cmp_gt_i32_e64 s7, s21, v132                             // 00000004929C: D4440007 00030815
	v_mov_b32_e32 v139, v131                                   // 0000000492A4: 7F160383
	v_mov_b16_e64 v148.l, 0                                    // 0000000492A8: D59C0094 00000080
	v_dual_mov_b32 v138, v130 :: v_dual_mov_b32 v137, v129     // 0000000492B0: CA100182 8A880181
	v_mov_b32_e32 v136, v128                                   // 0000000492B8: 7F100380
	s_and_b32 s6, s6, s7                                       // 0000000492BC: 8B060706
	s_delay_alu instid0(SALU_CYCLE_1)                          // 0000000492C0: BF870009
	s_and_saveexec_b32 s7, s6                                  // 0000000492C4: BE872006
	s_cbranch_execz 13                                         // 0000000492C8: BFA5000D <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x800>
	v_mov_b32_e32 v133, v128                                   // 0000000492CC: 7F0A0380
	v_mov_b16_e64 v148.l, 1                                    // 0000000492D0: D59C0094 00000081
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000492D8: BF870092
	v_lshlrev_b64 v[129:130], 10, v[132:133]                   // 0000000492DC: D73C0081 0003088A
	v_add_co_u32 v129, s6, v155, v129                          // 0000000492E4: D7000681 0003039B
	s_delay_alu instid0(VALU_DEP_1)                            // 0000000492EC: BF870001
	v_add_co_ci_u32_e64 v130, null, v156, v130, s6             // 0000000492F0: D5207C82 001B059C
	global_load_b128 v[136:139], v[129:130], off               // 0000000492F8: DC5E0000 887C0081
	s_or_b32 exec_lo, exec_lo, s7                              // 000000049300: 8C7E077E
	s_delay_alu instid0(SALU_CYCLE_1) | instskip(SKIP_3) | instid1(SALU_CYCLE_1)// 000000049304: BF8704C9
	s_or_b32 exec_lo, exec_lo, s24                             // 000000049308: 8C7E187E
	v_dual_mov_b32 v143, 0 :: v_dual_mov_b32 v142, 0           // 00000004930C: CA100080 8F8E0080
	v_dual_mov_b32 v141, 0 :: v_dual_mov_b32 v140, 0           // 000000049314: CA100080 8D8C0080
	s_nor_b32 s6, s1, vcc_lo                                   // 00000004931C: 8F066A01
	s_and_saveexec_b32 s7, s6                                  // 000000049320: BE872006
	s_cbranch_execz 46                                         // 000000049324: BFA5002E <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x8e0>
	s_mov_b32 s6, exec_lo                                      // 000000049328: BE86007E
	v_cmpx_le_u32_e64 s16, v134                                // 00000004932C: D4CB007E 00030C10
	s_xor_b32 s6, exec_lo, s6                                  // 000000049334: 8D06067E
	s_cbranch_execz 12                                         // 000000049338: BFA5000C <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x86c>
	v_dual_mov_b32 v130, v128 :: v_dual_add_nc_u32 v129, s13, v168// 00000004933C: CA200180 8281500D
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049344: BF870091
	v_lshlrev_b64 v[129:130], 2, v[129:130]                    // 000000049348: D73C0081 00030282
	v_add_co_u32 v129, vcc_lo, s10, v129                       // 000000049350: D7006A81 0003020A
	s_delay_alu instid0(VALU_DEP_1)                            // 000000049358: BF870001
	v_add_co_ci_u32_e64 v130, null, s11, v130, vcc_lo          // 00000004935C: D5207C82 01AB040B
	global_load_b32 v129, v[129:130], off                      // 000000049364: DC520000 817C0081
	s_and_not1_saveexec_b32 s6, s6                             // 00000004936C: BE863006
	s_cbranch_execz 2                                          // 000000049370: BFA50002 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x87c>
	s_waitcnt vmcnt(0)                                         // 000000049374: BF8903F7
	v_add_nc_u32_e32 v129, s13, v169                           // 000000049378: 4B03520D
	s_or_b32 exec_lo, exec_lo, s6                              // 00000004937C: 8C7E067E
	s_waitcnt vmcnt(0)                                         // 000000049380: BF8903F7
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_4) | instid1(SALU_CYCLE_1)// 000000049384: BF8704D1
	v_cmp_lt_i32_e32 vcc_lo, -1, v129                          // 000000049388: 7C8302C1
	v_cmp_gt_i32_e64 s6, s21, v129                             // 00000004938C: D4440006 00030215
	v_dual_mov_b32 v143, 0 :: v_dual_mov_b32 v142, 0           // 000000049394: CA100080 8F8E0080
	v_dual_mov_b32 v141, 0 :: v_dual_mov_b32 v140, 0           // 00000004939C: CA100080 8D8C0080
	s_and_b32 s24, vcc_lo, s6                                  // 0000000493A4: 8B18066A
	s_and_saveexec_b32 s6, s24                                 // 0000000493A8: BE862018
	s_cbranch_execz 11                                         // 0000000493AC: BFA5000B <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x8dc>
	v_mov_b32_e32 v130, v128                                   // 0000000493B0: 7F040380
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000493B4: BF870091
	v_lshlrev_b64 v[129:130], 10, v[129:130]                   // 0000000493B8: D73C0081 0003028A
	v_add_co_u32 v129, vcc_lo, v155, v129                      // 0000000493C0: D7006A81 0003039B
	s_delay_alu instid0(VALU_DEP_1)                            // 0000000493C8: BF870001
	v_add_co_ci_u32_e64 v130, null, v156, v130, vcc_lo         // 0000000493CC: D5207C82 01AB059C
	global_load_b128 v[140:143], v[129:130], off offset:512    // 0000000493D4: DC5E0200 8C7C0081
	s_or_b32 exec_lo, exec_lo, s6                              // 0000000493DC: 8C7E067E
	s_delay_alu instid0(SALU_CYCLE_1)                          // 0000000493E0: BF870009
	s_or_b32 exec_lo, exec_lo, s7                              // 0000000493E4: 8C7E077E
	ds_load_b128 v[172:175], v157                              // 0000000493E8: DBFC0000 AC00009D
	ds_load_b128 v[176:179], v157 offset:16                    // 0000000493F0: DBFC0010 B000009D
	v_mov_b32_e32 v135, v128                                   // 0000000493F8: 7F0E0380
	v_mov_b32_e32 v129, v128                                   // 0000000493FC: 7F020380
	v_mov_b32_e32 v130, v128                                   // 000000049400: 7F040380
	v_mov_b32_e32 v131, v128                                   // 000000049404: 7F060380
	v_mov_b32_e32 v132, v128                                   // 000000049408: 7F080380
	v_mov_b32_e32 v133, v128                                   // 00000004940C: 7F0A0380
	v_mov_b32_e32 v134, v128                                   // 000000049410: 7F0C0380
	v_mov_b32_e32 v187, v135                                   // 000000049414: 7F760387
	v_dual_mov_b32 v183, v131 :: v_dual_mov_b32 v182, v130     // 000000049418: CA100183 B7B60182
	s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)// 000000049420: BF870214
	v_dual_mov_b32 v185, v133 :: v_dual_mov_b32 v184, v132     // 000000049424: CA100185 B9B80184
	v_dual_mov_b32 v186, v134 :: v_dual_mov_b32 v181, v129     // 00000004942C: CA100186 BAB40181
	v_mov_b32_e32 v180, v128                                   // 000000049434: 7F680380
	s_waitcnt lgkmcnt(0)                                       // 000000049438: BF89FC07
	s_delay_alu instid0(VALU_DEP_1)                            // 00000004943C: BF870001
	v_wmma_f32_16x16x16_f16 v[180:187], v[172:179], v[40:47], v[180:187]// 000000049440: CC4040B4 1ED251AC
	ds_load_b128 v[172:175], v157 offset:32                    // 000000049448: DBFC0020 AC00009D
	ds_load_b128 v[176:179], v157 offset:48                    // 000000049450: DBFC0030 B000009D
	s_waitcnt lgkmcnt(0)                                       // 000000049458: BF89FC07
	v_wmma_f32_16x16x16_f16 v[180:187], v[172:179], v[32:39], v[180:187]// 00000004945C: CC4040B4 1ED241AC
	ds_load_b128 v[172:175], v157 offset:64                    // 000000049464: DBFC0040 AC00009D
	ds_load_b128 v[176:179], v157 offset:80                    // 00000004946C: DBFC0050 B000009D
	s_waitcnt lgkmcnt(0)                                       // 000000049474: BF89FC07
	v_wmma_f32_16x16x16_f16 v[180:187], v[172:179], v[56:63], v[180:187]// 000000049478: CC4040B4 1ED271AC
	ds_load_b128 v[172:175], v157 offset:96                    // 000000049480: DBFC0060 AC00009D
	ds_load_b128 v[176:179], v157 offset:112                   // 000000049488: DBFC0070 B000009D
	s_waitcnt lgkmcnt(0)                                       // 000000049490: BF89FC07
	v_wmma_f32_16x16x16_f16 v[180:187], v[172:179], v[48:55], v[180:187]// 000000049494: CC4040B4 1ED261AC
	ds_load_b128 v[172:175], v157 offset:128                   // 00000004949C: DBFC0080 AC00009D
	ds_load_b128 v[176:179], v157 offset:144                   // 0000000494A4: DBFC0090 B000009D
	s_waitcnt lgkmcnt(0)                                       // 0000000494AC: BF89FC07
	v_wmma_f32_16x16x16_f16 v[180:187], v[172:179], v[72:79], v[180:187]// 0000000494B0: CC4040B4 1ED291AC
	ds_load_b128 v[172:175], v157 offset:160                   // 0000000494B8: DBFC00A0 AC00009D
	ds_load_b128 v[176:179], v157 offset:176                   // 0000000494C0: DBFC00B0 B000009D
	s_waitcnt lgkmcnt(0)                                       // 0000000494C8: BF89FC07
	v_wmma_f32_16x16x16_f16 v[180:187], v[172:179], v[64:71], v[180:187]// 0000000494CC: CC4040B4 1ED281AC
	ds_load_b128 v[172:175], v157 offset:192                   // 0000000494D4: DBFC00C0 AC00009D
	ds_load_b128 v[176:179], v157 offset:208                   // 0000000494DC: DBFC00D0 B000009D
	s_waitcnt lgkmcnt(0)                                       // 0000000494E4: BF89FC07
	v_wmma_f32_16x16x16_f16 v[180:187], v[172:179], v[88:95], v[180:187]// 0000000494E8: CC4040B4 1ED2B1AC
	ds_load_b128 v[172:175], v157 offset:224                   // 0000000494F0: DBFC00E0 AC00009D
	ds_load_b128 v[176:179], v157 offset:240                   // 0000000494F8: DBFC00F0 B000009D
	s_waitcnt lgkmcnt(0)                                       // 000000049500: BF89FC07
	v_wmma_f32_16x16x16_f16 v[180:187], v[172:179], v[80:87], v[180:187]// 000000049504: CC4040B4 1ED2A1AC
	v_dual_mov_b32 v134, 0xff800000 :: v_dual_add_nc_u32 v173, s13, v152// 00000004950C: CA2000FF 86AD300D FF800000
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_3)// 000000049518: BF870192
	v_dual_mul_f32 v144, s22, v180 :: v_dual_mul_f32 v145, s22, v181// 00000004951C: C8C76816 90916A16
	v_dual_mul_f32 v146, s22, v182 :: v_dual_mul_f32 v147, s22, v183// 000000049524: C8C76C16 92936E16
	s_delay_alu instid0(VALU_DEP_3)                            // 00000004952C: BF870003
	v_cmp_gt_u32_e32 vcc_lo, s17, v173                         // 000000049530: 7C995A11
	v_dual_mul_f32 v129, s22, v184 :: v_dual_mul_f32 v130, s22, v185// 000000049534: C8C77016 81837216
	v_dual_mul_f32 v131, s22, v186 :: v_dual_mul_f32 v132, s22, v187// 00000004953C: C8C77416 83857616
	v_mov_b32_e32 v133, 0xff800000                             // 000000049544: 7F0A02FF FF800000
	s_and_b32 s7, s14, vcc_lo                                  // 00000004954C: 8B076A0E
	ds_store_b128 v158, v[144:147]                             // 000000049550: DB7C0000 0000909E
	ds_store_b128 v158, v[129:132] offset:16                   // 000000049558: DB7C0010 0000819E
	s_waitcnt lgkmcnt(0)                                       // 000000049560: BF89FC07
	s_barrier                                                  // 000000049564: BFBD0000
	s_and_saveexec_b32 s6, s7                                  // 000000049568: BE862007
	s_cbranch_execz 19                                         // 00000004956C: BFA50013 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0xabc>
	ds_load_b32 v135, v164                                     // 000000049570: D8D80000 870000A4
	ds_load_b32 v172, v165                                     // 000000049578: D8D80000 AC0000A5
	ds_load_b32 v174, v166                                     // 000000049580: D8D80000 AE0000A6
	ds_load_u16_d16 v134, v167                                 // 000000049588: DA980000 860000A7
	s_waitcnt lgkmcnt(3)                                       // 000000049590: BF89FC37
	v_add_f32_e32 v135, v144, v135                             // 000000049594: 070F0F90
	s_waitcnt lgkmcnt(0)                                       // 000000049598: BF89FC07
	v_cmp_ne_u16_e64 vcc_lo, 0, v134.l                         // 00000004959C: D43D006A 00030C80
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000495A4: BF870092
	v_add_f32_e32 v135, v135, v172                             // 0000000495A8: 070F5987
	v_add_f32_e32 v135, v135, v174                             // 0000000495AC: 070F5D87
	s_delay_alu instid0(VALU_DEP_1)                            // 0000000495B0: BF870001
	v_cndmask_b32_e32 v134, 0xff800000, v135, vcc_lo           // 0000000495B4: 030D0EFF FF800000
	s_or_b32 exec_lo, exec_lo, s6                              // 0000000495BC: 8C7E067E
	v_add_nc_u32_e32 v135, 2, v173                             // 0000000495C0: 4B0F5A82
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(SALU_CYCLE_1)// 0000000495C4: BF8704A1
	v_cmp_gt_u32_e32 vcc_lo, s17, v135                         // 0000000495C8: 7C990E11
	s_and_b32 s7, s14, vcc_lo                                  // 0000000495CC: 8B076A0E
	s_and_saveexec_b32 s6, s7                                  // 0000000495D0: BE862007
	s_cbranch_execz 19                                         // 0000000495D4: BFA50013 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0xb24>
	ds_load_b32 v135, v164 offset:4                            // 0000000495D8: D8D80004 870000A4
	ds_load_b32 v144, v165 offset:4                            // 0000000495E0: D8D80004 900000A5
	ds_load_b32 v172, v166 offset:4                            // 0000000495E8: D8D80004 AC0000A6
	ds_load_u16_d16 v133, v167 offset:4                        // 0000000495F0: DA980004 850000A7
	s_waitcnt lgkmcnt(3)                                       // 0000000495F8: BF89FC37
	v_add_f32_e32 v135, v145, v135                             // 0000000495FC: 070F0F91
	s_waitcnt lgkmcnt(0)                                       // 000000049600: BF89FC07
	v_cmp_ne_u16_e64 vcc_lo, 0, v133.l                         // 000000049604: D43D006A 00030A80
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004960C: BF870092
	v_add_f32_e32 v135, v135, v144                             // 000000049610: 070F2187
	v_add_f32_e32 v135, v135, v172                             // 000000049614: 070F5987
	s_delay_alu instid0(VALU_DEP_1)                            // 000000049618: BF870001
	v_cndmask_b32_e32 v133, 0xff800000, v135, vcc_lo           // 00000004961C: 030B0EFF FF800000
	s_or_b32 exec_lo, exec_lo, s6                              // 000000049624: 8C7E067E
	v_dual_mov_b32 v144, 0xff800000 :: v_dual_add_nc_u32 v135, 4, v173// 000000049628: CA2000FF 90875A84 FF800000
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_2) | instid1(SALU_CYCLE_1)// 000000049634: BF8704B1
	v_cmp_gt_u32_e32 vcc_lo, s17, v135                         // 000000049638: 7C990E11
	v_mov_b32_e32 v135, 0xff800000                             // 00000004963C: 7F0E02FF FF800000
	s_and_b32 s7, s14, vcc_lo                                  // 000000049644: 8B076A0E
	s_and_saveexec_b32 s6, s7                                  // 000000049648: BE862007
	s_cbranch_execz 19                                         // 00000004964C: BFA50013 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0xb9c>
	ds_load_b32 v145, v164 offset:8                            // 000000049650: D8D80008 910000A4
	ds_load_b32 v172, v165 offset:8                            // 000000049658: D8D80008 AC0000A5
	ds_load_b32 v174, v166 offset:8                            // 000000049660: D8D80008 AE0000A6
	ds_load_u16_d16 v144, v167 offset:8                        // 000000049668: DA980008 900000A7
	s_waitcnt lgkmcnt(3)                                       // 000000049670: BF89FC37
	v_add_f32_e32 v145, v146, v145                             // 000000049674: 07232392
	s_waitcnt lgkmcnt(0)                                       // 000000049678: BF89FC07
	v_cmp_ne_u16_e64 vcc_lo, 0, v144.l                         // 00000004967C: D43D006A 00032080
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049684: BF870092
	v_add_f32_e32 v145, v145, v172                             // 000000049688: 07235991
	v_add_f32_e32 v145, v145, v174                             // 00000004968C: 07235D91
	s_delay_alu instid0(VALU_DEP_1)                            // 000000049690: BF870001
	v_cndmask_b32_e32 v144, 0xff800000, v145, vcc_lo           // 000000049694: 032122FF FF800000
	s_or_b32 exec_lo, exec_lo, s6                              // 00000004969C: 8C7E067E
	v_add_nc_u32_e32 v145, 6, v173                             // 0000000496A0: 4B235A86
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(SALU_CYCLE_1)// 0000000496A4: BF8704A1
	v_cmp_gt_u32_e32 vcc_lo, s17, v145                         // 0000000496A8: 7C992211
	s_and_b32 s7, s14, vcc_lo                                  // 0000000496AC: 8B076A0E
	s_and_saveexec_b32 s6, s7                                  // 0000000496B0: BE862007
	s_cbranch_execz 19                                         // 0000000496B4: BFA50013 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0xc04>
	ds_load_b32 v145, v164 offset:12                           // 0000000496B8: D8D8000C 910000A4
	ds_load_b32 v146, v165 offset:12                           // 0000000496C0: D8D8000C 920000A5
	ds_load_b32 v172, v166 offset:12                           // 0000000496C8: D8D8000C AC0000A6
	ds_load_u16_d16 v135, v167 offset:12                       // 0000000496D0: DA98000C 870000A7
	s_waitcnt lgkmcnt(3)                                       // 0000000496D8: BF89FC37
	v_add_f32_e32 v145, v147, v145                             // 0000000496DC: 07232393
	s_waitcnt lgkmcnt(0)                                       // 0000000496E0: BF89FC07
	v_cmp_ne_u16_e64 vcc_lo, 0, v135.l                         // 0000000496E4: D43D006A 00030E80
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000496EC: BF870092
	v_add_f32_e32 v145, v145, v146                             // 0000000496F0: 07232591
	v_add_f32_e32 v145, v145, v172                             // 0000000496F4: 07235991
	s_delay_alu instid0(VALU_DEP_1)                            // 0000000496F8: BF870001
	v_cndmask_b32_e32 v135, 0xff800000, v145, vcc_lo           // 0000000496FC: 030F22FF FF800000
	s_or_b32 exec_lo, exec_lo, s6                              // 000000049704: 8C7E067E
	v_dual_mov_b32 v146, 0xff800000 :: v_dual_add_nc_u32 v145, 8, v173// 000000049708: CA2000FF 92915A88 FF800000
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_2) | instid1(SALU_CYCLE_1)// 000000049714: BF8704B1
	v_cmp_gt_u32_e32 vcc_lo, s17, v145                         // 000000049718: 7C992211
	v_mov_b32_e32 v145, 0xff800000                             // 00000004971C: 7F2202FF FF800000
	s_and_b32 s7, s14, vcc_lo                                  // 000000049724: 8B076A0E
	s_and_saveexec_b32 s6, s7                                  // 000000049728: BE862007
	s_cbranch_execz 19                                         // 00000004972C: BFA50013 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0xc7c>
	ds_load_b32 v147, v164 offset:16                           // 000000049730: D8D80010 930000A4
	ds_load_b32 v172, v165 offset:16                           // 000000049738: D8D80010 AC0000A5
	ds_load_b32 v174, v166 offset:16                           // 000000049740: D8D80010 AE0000A6
	ds_load_u16_d16 v146, v167 offset:16                       // 000000049748: DA980010 920000A7
	s_waitcnt lgkmcnt(3)                                       // 000000049750: BF89FC37
	v_add_f32_e32 v129, v129, v147                             // 000000049754: 07032781
	s_waitcnt lgkmcnt(0)                                       // 000000049758: BF89FC07
	v_cmp_ne_u16_e64 vcc_lo, 0, v146.l                         // 00000004975C: D43D006A 00032480
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049764: BF870092
	v_add_f32_e32 v129, v129, v172                             // 000000049768: 07035981
	v_add_f32_e32 v129, v129, v174                             // 00000004976C: 07035D81
	s_delay_alu instid0(VALU_DEP_1)                            // 000000049770: BF870001
	v_cndmask_b32_e32 v146, 0xff800000, v129, vcc_lo           // 000000049774: 032502FF FF800000
	s_or_b32 exec_lo, exec_lo, s6                              // 00000004977C: 8C7E067E
	v_add_nc_u32_e32 v129, 10, v173                            // 000000049780: 4B035A8A
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(SALU_CYCLE_1)// 000000049784: BF8704A1
	v_cmp_gt_u32_e32 vcc_lo, s17, v129                         // 000000049788: 7C990211
	s_and_b32 s7, s14, vcc_lo                                  // 00000004978C: 8B076A0E
	s_and_saveexec_b32 s6, s7                                  // 000000049790: BE862007
	s_cbranch_execz 19                                         // 000000049794: BFA50013 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0xce4>
	ds_load_b32 v145, v164 offset:20                           // 000000049798: D8D80014 910000A4
	ds_load_b32 v147, v165 offset:20                           // 0000000497A0: D8D80014 930000A5
	ds_load_b32 v172, v166 offset:20                           // 0000000497A8: D8D80014 AC0000A6
	ds_load_u16_d16 v129, v167 offset:20                       // 0000000497B0: DA980014 810000A7
	s_waitcnt lgkmcnt(3)                                       // 0000000497B8: BF89FC37
	v_add_f32_e32 v130, v130, v145                             // 0000000497BC: 07052382
	s_waitcnt lgkmcnt(0)                                       // 0000000497C0: BF89FC07
	v_cmp_ne_u16_e64 vcc_lo, 0, v129.l                         // 0000000497C4: D43D006A 00030280
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000497CC: BF870092
	v_add_f32_e32 v130, v130, v147                             // 0000000497D0: 07052782
	v_add_f32_e32 v130, v130, v172                             // 0000000497D4: 07055982
	s_delay_alu instid0(VALU_DEP_1)                            // 0000000497D8: BF870001
	v_cndmask_b32_e32 v145, 0xff800000, v130, vcc_lo           // 0000000497DC: 032304FF FF800000
	s_or_b32 exec_lo, exec_lo, s6                              // 0000000497E4: 8C7E067E
	v_dual_mov_b32 v172, 0xff800000 :: v_dual_add_nc_u32 v129, 12, v173// 0000000497E8: CA2000FF AC815A8C FF800000
	v_mov_b32_e32 v147, 0xff800000                             // 0000000497F4: 7F2602FF FF800000
	s_delay_alu instid0(VALU_DEP_2) | instskip(SKIP_1) | instid1(SALU_CYCLE_1)// 0000000497FC: BF8704A2
	v_cmp_gt_u32_e32 vcc_lo, s17, v129                         // 000000049800: 7C990211
	s_and_b32 s7, s14, vcc_lo                                  // 000000049804: 8B076A0E
	s_and_saveexec_b32 s6, s7                                  // 000000049808: BE862007
	s_cbranch_execz 19                                         // 00000004980C: BFA50013 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0xd5c>
	ds_load_b32 v130, v164 offset:24                           // 000000049810: D8D80018 820000A4
	ds_load_b32 v172, v165 offset:24                           // 000000049818: D8D80018 AC0000A5
	ds_load_b32 v174, v166 offset:24                           // 000000049820: D8D80018 AE0000A6
	ds_load_u16_d16 v129, v167 offset:24                       // 000000049828: DA980018 810000A7
	s_waitcnt lgkmcnt(3)                                       // 000000049830: BF89FC37
	v_add_f32_e32 v130, v131, v130                             // 000000049834: 07050583
	s_waitcnt lgkmcnt(0)                                       // 000000049838: BF89FC07
	v_cmp_ne_u16_e64 vcc_lo, 0, v129.l                         // 00000004983C: D43D006A 00030280
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049844: BF870092
	v_add_f32_e32 v130, v130, v172                             // 000000049848: 07055982
	v_add_f32_e32 v130, v130, v174                             // 00000004984C: 07055D82
	s_delay_alu instid0(VALU_DEP_1)                            // 000000049850: BF870001
	v_cndmask_b32_e32 v172, 0xff800000, v130, vcc_lo           // 000000049854: 035904FF FF800000
	s_or_b32 exec_lo, exec_lo, s6                              // 00000004985C: 8C7E067E
	v_add_nc_u32_e32 v129, 14, v173                            // 000000049860: 4B035A8E
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(SALU_CYCLE_1)// 000000049864: BF8704A1
	v_cmp_gt_u32_e32 vcc_lo, s17, v129                         // 000000049868: 7C990211
	s_and_b32 s7, s14, vcc_lo                                  // 00000004986C: 8B076A0E
	s_and_saveexec_b32 s6, s7                                  // 000000049870: BE862007
	s_cbranch_execz 19                                         // 000000049874: BFA50013 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0xdc4>
	ds_load_b32 v130, v164 offset:28                           // 000000049878: D8D8001C 820000A4
	ds_load_b32 v131, v165 offset:28                           // 000000049880: D8D8001C 830000A5
	ds_load_b32 v147, v166 offset:28                           // 000000049888: D8D8001C 930000A6
	ds_load_u16_d16 v129, v167 offset:28                       // 000000049890: DA98001C 810000A7
	s_waitcnt lgkmcnt(3)                                       // 000000049898: BF89FC37
	v_add_f32_e32 v130, v132, v130                             // 00000004989C: 07050584
	s_waitcnt lgkmcnt(0)                                       // 0000000498A0: BF89FC07
	v_cmp_ne_u16_e64 vcc_lo, 0, v129.l                         // 0000000498A4: D43D006A 00030280
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000498AC: BF870092
	v_add_f32_e32 v130, v130, v131                             // 0000000498B0: 07050782
	v_add_f32_e32 v130, v130, v147                             // 0000000498B4: 07052782
	s_delay_alu instid0(VALU_DEP_1)                            // 0000000498B8: BF870001
	v_cndmask_b32_e32 v147, 0xff800000, v130, vcc_lo           // 0000000498BC: 032704FF FF800000
	s_or_b32 exec_lo, exec_lo, s6                              // 0000000498C4: 8C7E067E
	v_max3_f32 v129, v134, 0xff800000, v133                    // 0000000498C8: D61C0081 0615FF86 FF800000
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000498D4: BF870091
	v_max3_f32 v129, v129, v144, v135                          // 0000000498D8: D61C0081 061F2181
	v_max3_f32 v129, v129, v146, v145                          // 0000000498E0: D61C0081 06472581
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000498E8: BF870091
	v_max3_f32 v129, v129, v172, v147                          // 0000000498EC: D61C0081 064F5981
	v_mov_b32_e32 v130, v129                                   // 0000000498F4: 7F040381
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000498F8: BF870091
	v_permlanex16_b32 v130, v130, s23, 0xfedcba98              // 0000000498FC: D65C0082 03FC2F82 FEDCBA98
	v_max3_f32 v129, v171, v129, v130                          // 000000049908: D61C0081 060B03AB
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 000000049910: BF8700A1
	v_cmp_neq_f32_e32 vcc_lo, 0xff800000, v129                 // 000000049914: 7C3B02FF FF800000
	v_cndmask_b32_e32 v131, 0, v129, vcc_lo                    // 00000004991C: 03070280
	v_sub_f32_e32 v130, v171, v131                             // 000000049920: 090507AB
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(TRANS32_DEP_1)// 000000049924: BF870291
	v_exp_f32_e32 v130, v130                                   // 000000049928: 7F044B82
	v_cmp_neq_f32_e32 vcc_lo, 1.0, v130                        // 00000004992C: 7C3B04F2
	s_cbranch_vccz 64                                          // 000000049930: BFA30040 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0xf34>
	v_mul_f32_e32 v120, v130, v120                             // 000000049934: 10F0F182
	v_mul_f32_e32 v121, v130, v121                             // 000000049938: 10F2F382
	v_mul_f32_e32 v122, v130, v122                             // 00000004993C: 10F4F582
	v_mul_f32_e32 v123, v130, v123                             // 000000049940: 10F6F782
	v_mul_f32_e32 v124, v130, v124                             // 000000049944: 10F8F982
	v_mul_f32_e32 v125, v130, v125                             // 000000049948: 10FAFB82
	v_mul_f32_e32 v126, v130, v126                             // 00000004994C: 10FCFD82
	v_mul_f32_e32 v127, v130, v127                             // 000000049950: 10FEFF82
	v_mul_f32_e32 v112, v130, v112                             // 000000049954: 10E0E182
	v_mul_f32_e32 v113, v130, v113                             // 000000049958: 10E2E382
	v_mul_f32_e32 v114, v130, v114                             // 00000004995C: 10E4E582
	v_mul_f32_e32 v115, v130, v115                             // 000000049960: 10E6E782
	v_mul_f32_e32 v116, v130, v116                             // 000000049964: 10E8E982
	v_mul_f32_e32 v117, v130, v117                             // 000000049968: 10EAEB82
	v_mul_f32_e32 v118, v130, v118                             // 00000004996C: 10ECED82
	v_mul_f32_e32 v119, v130, v119                             // 000000049970: 10EEEF82
	v_mul_f32_e32 v104, v130, v104                             // 000000049974: 10D0D182
	v_mul_f32_e32 v105, v130, v105                             // 000000049978: 10D2D382
	v_mul_f32_e32 v106, v130, v106                             // 00000004997C: 10D4D582
	v_mul_f32_e32 v107, v130, v107                             // 000000049980: 10D6D782
	v_mul_f32_e32 v108, v130, v108                             // 000000049984: 10D8D982
	v_mul_f32_e32 v109, v130, v109                             // 000000049988: 10DADB82
	v_mul_f32_e32 v110, v130, v110                             // 00000004998C: 10DCDD82
	v_mul_f32_e32 v111, v130, v111                             // 000000049990: 10DEDF82
	v_mul_f32_e32 v96, v130, v96                               // 000000049994: 10C0C182
	v_mul_f32_e32 v97, v130, v97                               // 000000049998: 10C2C382
	v_mul_f32_e32 v98, v130, v98                               // 00000004999C: 10C4C582
	v_mul_f32_e32 v99, v130, v99                               // 0000000499A0: 10C6C782
	v_mul_f32_e32 v100, v130, v100                             // 0000000499A4: 10C8C982
	v_mul_f32_e32 v101, v130, v101                             // 0000000499A8: 10CACB82
	v_mul_f32_e32 v102, v130, v102                             // 0000000499AC: 10CCCD82
	v_mul_f32_e32 v103, v130, v103                             // 0000000499B0: 10CECF82
	v_mul_f32_e32 v24, v130, v24                               // 0000000499B4: 10303182
	v_mul_f32_e32 v25, v130, v25                               // 0000000499B8: 10323382
	v_mul_f32_e32 v26, v130, v26                               // 0000000499BC: 10343582
	v_mul_f32_e32 v27, v130, v27                               // 0000000499C0: 10363782
	v_mul_f32_e32 v28, v130, v28                               // 0000000499C4: 10383982
	v_mul_f32_e32 v29, v130, v29                               // 0000000499C8: 103A3B82
	v_mul_f32_e32 v30, v130, v30                               // 0000000499CC: 103C3D82
	v_mul_f32_e32 v31, v130, v31                               // 0000000499D0: 103E3F82
	v_mul_f32_e32 v16, v130, v16                               // 0000000499D4: 10202182
	v_mul_f32_e32 v17, v130, v17                               // 0000000499D8: 10222382
	v_mul_f32_e32 v18, v130, v18                               // 0000000499DC: 10242582
	v_mul_f32_e32 v19, v130, v19                               // 0000000499E0: 10262782
	v_mul_f32_e32 v20, v130, v20                               // 0000000499E4: 10282982
	v_mul_f32_e32 v21, v130, v21                               // 0000000499E8: 102A2B82
	v_mul_f32_e32 v22, v130, v22                               // 0000000499EC: 102C2D82
	v_mul_f32_e32 v23, v130, v23                               // 0000000499F0: 102E2F82
	v_mul_f32_e32 v8, v130, v8                                 // 0000000499F4: 10101182
	v_mul_f32_e32 v9, v130, v9                                 // 0000000499F8: 10121382
	v_mul_f32_e32 v10, v130, v10                               // 0000000499FC: 10141582
	v_mul_f32_e32 v11, v130, v11                               // 000000049A00: 10161782
	v_mul_f32_e32 v12, v130, v12                               // 000000049A04: 10181982
	v_mul_f32_e32 v13, v130, v13                               // 000000049A08: 101A1B82
	v_mul_f32_e32 v14, v130, v14                               // 000000049A0C: 101C1D82
	v_mul_f32_e32 v15, v130, v15                               // 000000049A10: 101E1F82
	v_mul_f32_e32 v0, v130, v0                                 // 000000049A14: 10000182
	v_mul_f32_e32 v1, v130, v1                                 // 000000049A18: 10020382
	v_mul_f32_e32 v2, v130, v2                                 // 000000049A1C: 10040582
	v_mul_f32_e32 v3, v130, v3                                 // 000000049A20: 10060782
	v_mul_f32_e32 v4, v130, v4                                 // 000000049A24: 10080982
	v_mul_f32_e32 v5, v130, v5                                 // 000000049A28: 100A0B82
	v_mul_f32_e32 v6, v130, v6                                 // 000000049A2C: 100C0D82
	v_mul_f32_e32 v7, v130, v7                                 // 000000049A30: 100E0F82
	v_sub_f32_e32 v132, v134, v131                             // 000000049A34: 09090786
	v_mov_b16_e64 v134.h, 0 op_sel:[0,1]                       // 000000049A38: D59C4086 00000080
	v_sub_f32_e32 v133, v133, v131                             // 000000049A40: 090B0785
	v_sub_f32_e32 v135, v135, v131                             // 000000049A44: 090F0787
	v_sub_f32_e32 v146, v146, v131                             // 000000049A48: 09250792
	v_exp_f32_e32 v132, v132                                   // 000000049A4C: 7F084B84
	v_sub_f32_e32 v145, v145, v131                             // 000000049A50: 09230791
	v_exp_f32_e32 v133, v133                                   // 000000049A54: 7F0A4B85
	v_exp_f32_e32 v135, v135                                   // 000000049A58: 7F0E4B87
	v_exp_f32_e32 v146, v146                                   // 000000049A5C: 7F244B92
	ds_load_b128 v[181:184], v159                              // 000000049A60: DBFC0000 B500009F
	ds_load_b128 v[185:188], v159 offset:16                    // 000000049A68: DBFC0010 B900009F
	v_exp_f32_e32 v145, v145                                   // 000000049A70: 7F224B91
	v_sub_f32_e32 v144, v144, v131                             // 000000049A74: 09210790
	v_cvt_f16_f32_e64 v134.l, v132                             // 000000049A78: D58A0086 00000184
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049A80: BF870092
	v_exp_f32_e32 v144, v144                                   // 000000049A84: 7F204B90
	v_mov_b32_e32 v171, v134                                   // 000000049A88: 7F560386
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049A8C: BF870091
	v_permlanex16_b32 v171, v171, s23, 0xfedcba98              // 000000049A90: D65C00AB 03FC2FAB FEDCBA98
	v_perm_b32 v173, v171, v134, v153                          // 000000049A9C: D64400AD 06670DAB
	v_cvt_f16_f32_e64 v134.l, v133                             // 000000049AA4: D58A0086 00000185
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049AAC: BF870091
	v_mov_b32_e32 v171, v134                                   // 000000049AB0: 7F560386
	v_permlanex16_b32 v171, v171, s23, 0xfedcba98              // 000000049AB4: D65C00AB 03FC2FAB FEDCBA98
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(TRANS32_DEP_1)// 000000049AC0: BF870291
	v_perm_b32 v174, v171, v134, v153                          // 000000049AC4: D64400AE 06670DAB
	v_cvt_f16_f32_e64 v134.l, v144                             // 000000049ACC: D58A0086 00000190
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049AD4: BF870091
	v_mov_b32_e32 v171, v134                                   // 000000049AD8: 7F560386
	v_permlanex16_b32 v171, v171, s23, 0xfedcba98              // 000000049ADC: D65C00AB 03FC2FAB FEDCBA98
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 000000049AE8: BF8700A1
	v_perm_b32 v175, v171, v134, v153                          // 000000049AEC: D64400AF 06670DAB
	v_cvt_f16_f32_e64 v134.l, v135                             // 000000049AF4: D58A0086 00000187
	v_mov_b32_e32 v171, v134                                   // 000000049AFC: 7F560386
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049B00: BF870091
	v_permlanex16_b32 v171, v171, s23, 0xfedcba98              // 000000049B04: D65C00AB 03FC2FAB FEDCBA98
	v_perm_b32 v176, v171, v134, v153                          // 000000049B10: D64400B0 06670DAB
	v_cvt_f16_f32_e64 v134.l, v146                             // 000000049B18: D58A0086 00000192
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049B20: BF870091
	v_mov_b32_e32 v171, v134                                   // 000000049B24: 7F560386
	v_permlanex16_b32 v171, v171, s23, 0xfedcba98              // 000000049B28: D65C00AB 03FC2FAB FEDCBA98
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_2) | instid1(VALU_DEP_2)// 000000049B34: BF870131
	v_perm_b32 v177, v171, v134, v153                          // 000000049B38: D64400B1 06670DAB
	v_cvt_f16_f32_e64 v134.l, v145                             // 000000049B40: D58A0086 00000191
	v_sub_f32_e32 v171, v172, v131                             // 000000049B48: 095707AC
	v_dual_sub_f32 v131, v147, v131 :: v_dual_mov_b32 v172, v134// 000000049B4C: C9510793 83AC0186
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049B54: BF870092
	v_exp_f32_e32 v171, v171                                   // 000000049B58: 7F564BAB
	v_exp_f32_e32 v131, v131                                   // 000000049B5C: 7F064B83
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049B60: BF870091
	v_permlanex16_b32 v172, v172, s23, 0xfedcba98              // 000000049B64: D65C00AC 03FC2FAC FEDCBA98
	v_perm_b32 v178, v172, v134, v153                          // 000000049B70: D64400B2 06670DAC
	s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049B78: BF870096
	v_cvt_f16_f32_e64 v134.l, v171                             // 000000049B7C: D58A0086 000001AB
	v_mov_b32_e32 v147, v134                                   // 000000049B84: 7F260386
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049B88: BF870091
	v_permlanex16_b32 v147, v147, s23, 0xfedcba98              // 000000049B8C: D65C0093 03FC2F93 FEDCBA98
	v_perm_b32 v179, v147, v134, v153                          // 000000049B98: D64400B3 06670D93
	s_delay_alu instid0(TRANS32_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049BA0: BF870095
	v_cvt_f16_f32_e64 v134.l, v131                             // 000000049BA4: D58A0086 00000183
	v_mov_b32_e32 v147, v134                                   // 000000049BAC: 7F260386
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049BB0: BF870091
	v_permlanex16_b32 v147, v147, s23, 0xfedcba98              // 000000049BB4: D65C0093 03FC2F93 FEDCBA98
	v_perm_b32 v180, v147, v134, v153                          // 000000049BC0: D64400B4 06670D93
	s_waitcnt lgkmcnt(0)                                       // 000000049BC8: BF89FC07
	s_delay_alu instid0(VALU_DEP_1)                            // 000000049BCC: BF870001
	v_wmma_f32_16x16x16_f16 v[120:127], v[181:188], v[173:180], v[120:127]// 000000049BD0: CC404078 1DE35BB5
	ds_load_b128 v[181:184], v159 offset:768                   // 000000049BD8: DBFC0300 B500009F
	ds_load_b128 v[185:188], v159 offset:784                   // 000000049BE0: DBFC0310 B900009F
	s_waitcnt lgkmcnt(0)                                       // 000000049BE8: BF89FC07
	v_wmma_f32_16x16x16_f16 v[112:119], v[181:188], v[173:180], v[112:119]// 000000049BEC: CC404070 1DC35BB5
	ds_load_b128 v[181:184], v159 offset:1536                  // 000000049BF4: DBFC0600 B500009F
	ds_load_b128 v[185:188], v159 offset:1552                  // 000000049BFC: DBFC0610 B900009F
	s_waitcnt lgkmcnt(0)                                       // 000000049C04: BF89FC07
	v_wmma_f32_16x16x16_f16 v[104:111], v[181:188], v[173:180], v[104:111]// 000000049C08: CC404068 1DA35BB5
	ds_load_b128 v[181:184], v159 offset:2304                  // 000000049C10: DBFC0900 B500009F
	ds_load_b128 v[185:188], v159 offset:2320                  // 000000049C18: DBFC0910 B900009F
	s_waitcnt lgkmcnt(0)                                       // 000000049C20: BF89FC07
	v_wmma_f32_16x16x16_f16 v[96:103], v[181:188], v[173:180], v[96:103]// 000000049C24: CC404060 1D835BB5
	ds_load_b128 v[181:184], v159 offset:3072                  // 000000049C2C: DBFC0C00 B500009F
	ds_load_b128 v[185:188], v159 offset:3088                  // 000000049C34: DBFC0C10 B900009F
	s_waitcnt lgkmcnt(0)                                       // 000000049C3C: BF89FC07
	v_wmma_f32_16x16x16_f16 v[24:31], v[181:188], v[173:180], v[24:31]// 000000049C40: CC404018 1C635BB5
	ds_load_b128 v[181:184], v159 offset:3840                  // 000000049C48: DBFC0F00 B500009F
	ds_load_b128 v[185:188], v159 offset:3856                  // 000000049C50: DBFC0F10 B900009F
	s_waitcnt lgkmcnt(0)                                       // 000000049C58: BF89FC07
	v_wmma_f32_16x16x16_f16 v[16:23], v[181:188], v[173:180], v[16:23]// 000000049C5C: CC404010 1C435BB5
	ds_load_b128 v[181:184], v159 offset:4608                  // 000000049C64: DBFC1200 B500009F
	ds_load_b128 v[185:188], v159 offset:4624                  // 000000049C6C: DBFC1210 B900009F
	s_waitcnt lgkmcnt(0)                                       // 000000049C74: BF89FC07
	v_wmma_f32_16x16x16_f16 v[8:15], v[181:188], v[173:180], v[8:15]// 000000049C78: CC404008 1C235BB5
	ds_load_b128 v[181:184], v159 offset:5376                  // 000000049C80: DBFC1500 B500009F
	ds_load_b128 v[185:188], v159 offset:5392                  // 000000049C88: DBFC1510 B900009F
	s_waitcnt lgkmcnt(0)                                       // 000000049C90: BF89FC07
	v_wmma_f32_16x16x16_f16 v[0:7], v[181:188], v[173:180], v[0:7]// 000000049C94: CC404000 1C035BB5
	v_add_f32_e32 v132, 0, v132                                // 000000049C9C: 07090880
	s_add_i32 s13, s13, 16                                     // 000000049CA0: 810D900D
	s_add_i32 s15, s15, 1                                      // 000000049CA4: 810F810F
	s_cmp_eq_u32 s12, s13                                      // 000000049CA8: BF060D0C
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049CAC: BF870091
	v_add_f32_e32 v132, v132, v133                             // 000000049CB0: 07090B84
	v_add_f32_e32 v132, v132, v144                             // 000000049CB4: 07092184
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049CB8: BF870091
	v_add_f32_e32 v132, v132, v135                             // 000000049CBC: 07090F84
	v_add_f32_e32 v132, v132, v146                             // 000000049CC0: 07092584
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049CC4: BF870091
	v_add_f32_e32 v132, v132, v145                             // 000000049CC8: 07092384
	v_add_f32_e32 v132, v132, v171                             // 000000049CCC: 07095784
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049CD0: BF870091
	v_add_f32_e32 v131, v132, v131                             // 000000049CD4: 07070784
	v_mov_b32_e32 v132, v131                                   // 000000049CD8: 7F080383
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049CDC: BF870091
	v_permlanex16_b32 v132, v132, s23, 0xfedcba98              // 000000049CE0: D65C0084 03FC2F84 FEDCBA98
	v_add_f32_e32 v131, v131, v132                             // 000000049CEC: 07070983
	s_delay_alu instid0(VALU_DEP_1)                            // 000000049CF0: BF870001
	v_fmac_f32_e32 v131, v170, v130                            // 000000049CF4: 570705AA
	s_cbranch_scc1 71                                          // 000000049CF8: BFA20047 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x1318>
	s_delay_alu instid0(VALU_DEP_1)                            // 000000049CFC: BF870001
	v_dual_mov_b32 v171, v129 :: v_dual_mov_b32 v170, v131     // 000000049D00: CA100181 ABAA0183
	s_branch 64774                                             // 000000049D08: BFA0FD06 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x624>
	v_mov_b32_e32 v127, 0                                      // 000000049D0C: 7EFE0280
	s_delay_alu instid0(VALU_DEP_1)                            // 000000049D10: BF870001
	v_dual_mov_b32 v131, 1.0 :: v_dual_mov_b32 v126, v127      // 000000049D14: CA1000F2 837E017F
	v_mov_b32_e32 v125, v127                                   // 000000049D1C: 7EFA037F
	v_mov_b32_e32 v124, v127                                   // 000000049D20: 7EF8037F
	v_mov_b32_e32 v123, v127                                   // 000000049D24: 7EF6037F
	v_mov_b32_e32 v122, v127                                   // 000000049D28: 7EF4037F
	v_mov_b32_e32 v121, v127                                   // 000000049D2C: 7EF2037F
	v_mov_b32_e32 v120, v127                                   // 000000049D30: 7EF0037F
	v_mov_b32_e32 v119, v127                                   // 000000049D34: 7EEE037F
	v_mov_b32_e32 v118, v127                                   // 000000049D38: 7EEC037F
	v_mov_b32_e32 v117, v127                                   // 000000049D3C: 7EEA037F
	v_mov_b32_e32 v116, v127                                   // 000000049D40: 7EE8037F
	v_mov_b32_e32 v115, v127                                   // 000000049D44: 7EE6037F
	v_mov_b32_e32 v114, v127                                   // 000000049D48: 7EE4037F
	v_mov_b32_e32 v113, v127                                   // 000000049D4C: 7EE2037F
	v_mov_b32_e32 v112, v127                                   // 000000049D50: 7EE0037F
	v_mov_b32_e32 v111, v127                                   // 000000049D54: 7EDE037F
	v_mov_b32_e32 v110, v127                                   // 000000049D58: 7EDC037F
	v_mov_b32_e32 v109, v127                                   // 000000049D5C: 7EDA037F
	v_mov_b32_e32 v108, v127                                   // 000000049D60: 7ED8037F
	v_mov_b32_e32 v107, v127                                   // 000000049D64: 7ED6037F
	v_mov_b32_e32 v106, v127                                   // 000000049D68: 7ED4037F
	v_mov_b32_e32 v105, v127                                   // 000000049D6C: 7ED2037F
	v_mov_b32_e32 v104, v127                                   // 000000049D70: 7ED0037F
	v_mov_b32_e32 v103, v127                                   // 000000049D74: 7ECE037F
	v_mov_b32_e32 v102, v127                                   // 000000049D78: 7ECC037F
	v_mov_b32_e32 v101, v127                                   // 000000049D7C: 7ECA037F
	v_mov_b32_e32 v100, v127                                   // 000000049D80: 7EC8037F
	v_mov_b32_e32 v99, v127                                    // 000000049D84: 7EC6037F
	v_mov_b32_e32 v98, v127                                    // 000000049D88: 7EC4037F
	v_mov_b32_e32 v97, v127                                    // 000000049D8C: 7EC2037F
	v_mov_b32_e32 v96, v127                                    // 000000049D90: 7EC0037F
	v_mov_b32_e32 v31, v127                                    // 000000049D94: 7E3E037F
	v_mov_b32_e32 v30, v127                                    // 000000049D98: 7E3C037F
	v_mov_b32_e32 v29, v127                                    // 000000049D9C: 7E3A037F
	v_mov_b32_e32 v28, v127                                    // 000000049DA0: 7E38037F
	v_mov_b32_e32 v27, v127                                    // 000000049DA4: 7E36037F
	v_mov_b32_e32 v26, v127                                    // 000000049DA8: 7E34037F
	v_mov_b32_e32 v25, v127                                    // 000000049DAC: 7E32037F
	v_mov_b32_e32 v24, v127                                    // 000000049DB0: 7E30037F
	v_mov_b32_e32 v23, v127                                    // 000000049DB4: 7E2E037F
	v_mov_b32_e32 v22, v127                                    // 000000049DB8: 7E2C037F
	v_mov_b32_e32 v21, v127                                    // 000000049DBC: 7E2A037F
	v_mov_b32_e32 v20, v127                                    // 000000049DC0: 7E28037F
	v_mov_b32_e32 v19, v127                                    // 000000049DC4: 7E26037F
	v_mov_b32_e32 v18, v127                                    // 000000049DC8: 7E24037F
	v_mov_b32_e32 v17, v127                                    // 000000049DCC: 7E22037F
	v_mov_b32_e32 v16, v127                                    // 000000049DD0: 7E20037F
	v_mov_b32_e32 v15, v127                                    // 000000049DD4: 7E1E037F
	v_mov_b32_e32 v14, v127                                    // 000000049DD8: 7E1C037F
	v_mov_b32_e32 v13, v127                                    // 000000049DDC: 7E1A037F
	v_mov_b32_e32 v12, v127                                    // 000000049DE0: 7E18037F
	v_mov_b32_e32 v11, v127                                    // 000000049DE4: 7E16037F
	v_mov_b32_e32 v10, v127                                    // 000000049DE8: 7E14037F
	v_mov_b32_e32 v9, v127                                     // 000000049DEC: 7E12037F
	v_mov_b32_e32 v8, v127                                     // 000000049DF0: 7E10037F
	v_mov_b32_e32 v7, v127                                     // 000000049DF4: 7E0E037F
	v_mov_b32_e32 v6, v127                                     // 000000049DF8: 7E0C037F
	s_waitcnt vmcnt(0)                                         // 000000049DFC: BF8903F7
	v_mov_b32_e32 v5, v127                                     // 000000049E00: 7E0A037F
	v_mov_b32_e32 v4, v127                                     // 000000049E04: 7E08037F
	v_mov_b32_e32 v3, v127                                     // 000000049E08: 7E06037F
	v_mov_b32_e32 v2, v127                                     // 000000049E0C: 7E04037F
	v_mov_b32_e32 v1, v127                                     // 000000049E10: 7E02037F
	v_mov_b32_e32 v0, v127                                     // 000000049E14: 7E00037F
	s_and_b32 vcc_lo, exec_lo, s14                             // 000000049E18: 8B6A0E7E
	s_cbranch_vccz 916                                         // 000000049E1C: BFA30394 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x2170>
	s_delay_alu instid0(VALU_DEP_1)                            // 000000049E20: BF870001
	v_div_scale_f32 v32, null, v131, v131, 1.0                 // 000000049E24: D6FC7C20 03CB0783
	v_div_scale_f32 v36, vcc_lo, 1.0, v131, 1.0                // 000000049E2C: D6FC6A24 03CB06F2
	s_lshl_b64 s[4:5], s[2:3], 17                              // 000000049E34: 84849102
	v_rcp_f32_e32 v33, v32                                     // 000000049E38: 7E425520
	s_add_u32 s4, s8, s4                                       // 000000049E3C: 80040408
	s_addc_u32 s5, s9, s5                                      // 000000049E40: 82050509
	v_cmp_eq_u32_e64 s1, 3, v149                               // 000000049E44: D44A0001 00032A83
	s_cmp_lg_u64 s[18:19], 0                                   // 000000049E4C: BF118012
	v_dual_mov_b32 v35, 0 :: v_dual_lshlrev_b32 v38, 11, v150  // 000000049E50: CA220080 23272C8B
	s_delay_alu instid0(TRANS32_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049E58: BF870095
	v_fma_f32 v34, -v32, v33, 1.0                              // 000000049E5C: D6130022 23CA4320
	v_fmac_f32_e32 v33, v34, v33                               // 000000049E64: 56424322
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049E68: BF870091
	v_mul_f32_e32 v34, v36, v33                                // 000000049E6C: 10444324
	v_fma_f32 v37, -v32, v34, v36                              // 000000049E70: D6130025 24924520
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049E78: BF870091
	v_dual_fmac_f32 v34, v37, v33 :: v_dual_lshlrev_b32 v39, 2, v151// 000000049E7C: C8224325 22272E82
	v_fma_f32 v32, -v32, v34, v36                              // 000000049E84: D6130020 24924520
	v_add_co_u32 v36, s4, s4, v38                              // 000000049E8C: D7000424 00024C04
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_3)// 000000049E94: BF870191
	v_add_co_ci_u32_e64 v38, null, s5, 0, s4                   // 000000049E98: D5207C26 00110005
	v_div_fmas_f32 v32, v32, v33, v34                          // 000000049EA0: D6370020 048A4320
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049EA8: BF870093
	v_add_co_u32 v33, vcc_lo, v36, v39                         // 000000049EAC: D7006A21 00024F24
	v_add_co_ci_u32_e64 v36, null, 0, v38, vcc_lo              // 000000049EB4: D5207C24 01AA4C80
	s_delay_alu instid0(VALU_DEP_3)                            // 000000049EBC: BF870003
	v_div_fixup_f32 v32, v32, v131, 1.0                        // 000000049EC0: D6270020 03CB0720
	v_cmp_lt_f32_e32 vcc_lo, 0, v131                           // 000000049EC8: 7C230680
	s_cselect_b32 s4, -1, 0                                    // 000000049ECC: 980480C1
	s_lshl_b64 s[2:3], s[2:3], 8                               // 000000049ED0: 84828802
	s_and_b32 s1, s1, s4                                       // 000000049ED4: 8B010401
	s_add_u32 s2, s18, s2                                      // 000000049ED8: 80020212
	v_cndmask_b32_e32 v34, 0, v32, vcc_lo                      // 000000049EDC: 02444080
	v_lshlrev_b32_e32 v37, 2, v152                             // 000000049EE0: 304B3082
	s_addc_u32 s3, s19, s3                                     // 000000049EE4: 82030313
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_2)// 000000049EE8: BF870112
	v_mul_f32_e32 v38, v34, v122                               // 000000049EEC: 104CF522
	v_add_co_u32 v32, vcc_lo, v33, v37                         // 000000049EF0: D7006A20 00024B21
	s_delay_alu instid0(VALU_DEP_1)                            // 000000049EF8: BF870001
	v_add_co_ci_u32_e64 v33, null, 0, v36, vcc_lo              // 000000049EFC: D5207C21 01AA4880
	v_mul_f32_e32 v36, v34, v120                               // 000000049F04: 1048F122
	v_mul_f32_e32 v37, v34, v121                               // 000000049F08: 104AF322
	v_mul_f32_e32 v39, v34, v123                               // 000000049F0C: 104EF722
	v_mul_f32_e32 v40, v34, v124                               // 000000049F10: 1050F922
	v_mul_f32_e32 v41, v34, v125                               // 000000049F14: 1052FB22
	v_mul_f32_e32 v42, v34, v126                               // 000000049F18: 1054FD22
	v_mul_f32_e32 v43, v34, v127                               // 000000049F1C: 1056FF22
	v_mul_f32_e32 v44, v34, v112                               // 000000049F20: 1058E122
	v_mul_f32_e32 v45, v34, v113                               // 000000049F24: 105AE322
	v_mul_f32_e32 v46, v34, v114                               // 000000049F28: 105CE522
	v_mul_f32_e32 v47, v34, v115                               // 000000049F2C: 105EE722
	v_mul_f32_e32 v48, v34, v116                               // 000000049F30: 1060E922
	global_store_b32 v[32:33], v36, off                        // 000000049F34: DC6A0000 007C2420
	v_mul_f32_e32 v36, v34, v117                               // 000000049F3C: 1048EB22
	global_store_b32 v[32:33], v37, off offset:8               // 000000049F40: DC6A0008 007C2520
	global_store_b32 v[32:33], v38, off offset:16              // 000000049F48: DC6A0010 007C2620
	global_store_b32 v[32:33], v39, off offset:24              // 000000049F50: DC6A0018 007C2720
	global_store_b32 v[32:33], v40, off offset:32              // 000000049F58: DC6A0020 007C2820
	global_store_b32 v[32:33], v41, off offset:40              // 000000049F60: DC6A0028 007C2920
	global_store_b32 v[32:33], v42, off offset:48              // 000000049F68: DC6A0030 007C2A20
	global_store_b32 v[32:33], v43, off offset:56              // 000000049F70: DC6A0038 007C2B20
	global_store_b32 v[32:33], v44, off offset:64              // 000000049F78: DC6A0040 007C2C20
	global_store_b32 v[32:33], v45, off offset:72              // 000000049F80: DC6A0048 007C2D20
	global_store_b32 v[32:33], v46, off offset:80              // 000000049F88: DC6A0050 007C2E20
	global_store_b32 v[32:33], v47, off offset:88              // 000000049F90: DC6A0058 007C2F20
	global_store_b32 v[32:33], v48, off offset:96              // 000000049F98: DC6A0060 007C3020
	v_mul_f32_e32 v37, v34, v118                               // 000000049FA0: 104AED22
	v_mul_f32_e32 v38, v34, v119                               // 000000049FA4: 104CEF22
	global_store_b32 v[32:33], v36, off offset:104             // 000000049FA8: DC6A0068 007C2420
	v_mul_f32_e32 v36, v34, v104                               // 000000049FB0: 1048D122
	global_store_b32 v[32:33], v37, off offset:112             // 000000049FB4: DC6A0070 007C2520
	global_store_b32 v[32:33], v38, off offset:120             // 000000049FBC: DC6A0078 007C2620
	v_mul_f32_e32 v37, v34, v105                               // 000000049FC4: 104AD322
	v_mul_f32_e32 v38, v34, v106                               // 000000049FC8: 104CD522
	global_store_b32 v[32:33], v36, off offset:128             // 000000049FCC: DC6A0080 007C2420
	v_mul_f32_e32 v36, v34, v107                               // 000000049FD4: 1048D722
	global_store_b32 v[32:33], v37, off offset:136             // 000000049FD8: DC6A0088 007C2520
	global_store_b32 v[32:33], v38, off offset:144             // 000000049FE0: DC6A0090 007C2620
	v_mul_f32_e32 v37, v34, v108                               // 000000049FE8: 104AD922
	v_mul_f32_e32 v38, v34, v109                               // 000000049FEC: 104CDB22
	global_store_b32 v[32:33], v36, off offset:152             // 000000049FF0: DC6A0098 007C2420
	v_mul_f32_e32 v36, v34, v110                               // 000000049FF8: 1048DD22
	global_store_b32 v[32:33], v37, off offset:160             // 000000049FFC: DC6A00A0 007C2520
	global_store_b32 v[32:33], v38, off offset:168             // 00000004A004: DC6A00A8 007C2620
	v_mul_f32_e32 v37, v34, v111                               // 00000004A00C: 104ADF22
	v_mul_f32_e32 v38, v34, v96                                // 00000004A010: 104CC122
	global_store_b32 v[32:33], v36, off offset:176             // 00000004A014: DC6A00B0 007C2420
	v_mul_f32_e32 v36, v34, v97                                // 00000004A01C: 1048C322
	global_store_b32 v[32:33], v37, off offset:184             // 00000004A020: DC6A00B8 007C2520
	global_store_b32 v[32:33], v38, off offset:192             // 00000004A028: DC6A00C0 007C2620
	v_mul_f32_e32 v37, v34, v98                                // 00000004A030: 104AC522
	v_mul_f32_e32 v38, v34, v99                                // 00000004A034: 104CC722
	global_store_b32 v[32:33], v36, off offset:200             // 00000004A038: DC6A00C8 007C2420
	v_mul_f32_e32 v36, v34, v100                               // 00000004A040: 1048C922
	global_store_b32 v[32:33], v37, off offset:208             // 00000004A044: DC6A00D0 007C2520
	global_store_b32 v[32:33], v38, off offset:216             // 00000004A04C: DC6A00D8 007C2620
	v_mul_f32_e32 v37, v34, v101                               // 00000004A054: 104ACB22
	global_store_b32 v[32:33], v36, off offset:224             // 00000004A058: DC6A00E0 007C2420
	v_mul_f32_e32 v36, v34, v102                               // 00000004A060: 1048CD22
	v_mul_f32_e32 v38, v34, v103                               // 00000004A064: 104CCF22
	v_mul_f32_e32 v24, v34, v24                                // 00000004A068: 10303122
	global_store_b32 v[32:33], v37, off offset:232             // 00000004A06C: DC6A00E8 007C2520
	global_store_b32 v[32:33], v36, off offset:240             // 00000004A074: DC6A00F0 007C2420
	global_store_b32 v[32:33], v38, off offset:248             // 00000004A07C: DC6A00F8 007C2620
	s_and_saveexec_b32 s4, s1                                  // 00000004A084: BE842001
	s_cbranch_execz 17                                         // 00000004A088: BFA50011 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x15d0>
	global_load_b64 v[35:36], v35, s[2:3]                      // 00000004A08C: DC560000 23020023
	v_mov_b32_e32 v37, v24                                     // 00000004A094: 7E4A0318
	s_mov_b32 s5, 0x76543210                                   // 00000004A098: BE8500FF 76543210
	s_delay_alu instid0(VALU_DEP_1) | instid1(SALU_CYCLE_1)    // 00000004A0A0: BF870481
	v_permlanex16_b32 v37, v37, s5, 0xfedcba98                 // 00000004A0A4: D65C0025 03FC0B25 FEDCBA98
	s_waitcnt vmcnt(0)                                         // 00000004A0B0: BF8903F7
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004A0B4: BF870091
	v_mul_f32_e32 v36, v36, v37                                // 00000004A0B8: 10484B24
	v_cndmask_b32_e64 v36, v36, -v36, s0                       // 00000004A0BC: D5010024 40024924
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004A0C4: BF870091
	v_fmac_f32_e32 v36, v24, v35                               // 00000004A0C8: 56484718
	v_mov_b32_e32 v24, v36                                     // 00000004A0CC: 7E300324
	s_or_b32 exec_lo, exec_lo, s4                              // 00000004A0D0: 8C7E047E
	v_mul_f32_e32 v25, v34, v25                                // 00000004A0D4: 10323322
	global_store_b32 v[32:33], v24, off offset:256             // 00000004A0D8: DC6A0100 007C1820
	s_and_saveexec_b32 s4, s1                                  // 00000004A0E0: BE842001
	s_cbranch_execz 18                                         // 00000004A0E4: BFA50012 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x1630>
	v_mov_b32_e32 v24, 0                                       // 00000004A0E8: 7E300280
	s_mov_b32 s5, 0x76543210                                   // 00000004A0EC: BE8500FF 76543210
	global_load_b64 v[35:36], v24, s[2:3] offset:8             // 00000004A0F4: DC560008 23020018
	v_mov_b32_e32 v24, v25                                     // 00000004A0FC: 7E300319
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 00000004A100: BF8700A1
	v_permlanex16_b32 v24, v24, s5, 0xfedcba98                 // 00000004A104: D65C0018 03FC0B18 FEDCBA98
	s_waitcnt vmcnt(0)                                         // 00000004A110: BF8903F7
	v_mul_f32_e32 v24, v36, v24                                // 00000004A114: 10303124
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004A118: BF870091
	v_cndmask_b32_e64 v24, v24, -v24, s0                       // 00000004A11C: D5010018 40023118
	v_fmac_f32_e32 v24, v25, v35                               // 00000004A124: 56304719
	s_delay_alu instid0(VALU_DEP_1)                            // 00000004A128: BF870001
	v_mov_b32_e32 v25, v24                                     // 00000004A12C: 7E320318
	s_or_b32 exec_lo, exec_lo, s4                              // 00000004A130: 8C7E047E
	v_mul_f32_e32 v24, v34, v26                                // 00000004A134: 10303522
	global_store_b32 v[32:33], v25, off offset:264             // 00000004A138: DC6A0108 007C1920
	s_and_saveexec_b32 s4, s1                                  // 00000004A140: BE842001
	s_cbranch_execz 18                                         // 00000004A144: BFA50012 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x1690>
	v_mov_b32_e32 v35, v24                                     // 00000004A148: 7E460318
	s_mov_b32 s5, 0x76543210                                   // 00000004A14C: BE8500FF 76543210
	s_delay_alu instid0(VALU_DEP_1) | instid1(SALU_CYCLE_1)    // 00000004A154: BF870481
	v_permlanex16_b32 v35, v35, s5, 0xfedcba98                 // 00000004A158: D65C0023 03FC0B23 FEDCBA98
	v_mov_b32_e32 v25, 0                                       // 00000004A164: 7E320280
	global_load_b64 v[25:26], v25, s[2:3] offset:16            // 00000004A168: DC560010 19020019
	s_waitcnt vmcnt(0)                                         // 00000004A170: BF8903F7
	v_mul_f32_e32 v26, v26, v35                                // 00000004A174: 1034471A
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004A178: BF870091
	v_cndmask_b32_e64 v26, v26, -v26, s0                       // 00000004A17C: D501001A 4002351A
	v_fmac_f32_e32 v26, v24, v25                               // 00000004A184: 56343318
	s_delay_alu instid0(VALU_DEP_1)                            // 00000004A188: BF870001
	v_mov_b32_e32 v24, v26                                     // 00000004A18C: 7E30031A
	s_or_b32 exec_lo, exec_lo, s4                              // 00000004A190: 8C7E047E
	v_mul_f32_e32 v25, v34, v27                                // 00000004A194: 10323722
	global_store_b32 v[32:33], v24, off offset:272             // 00000004A198: DC6A0110 007C1820
	s_and_saveexec_b32 s4, s1                                  // 00000004A1A0: BE842001
	s_cbranch_execz 18                                         // 00000004A1A4: BFA50012 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x16f0>
	v_mov_b32_e32 v24, 0                                       // 00000004A1A8: 7E300280
	s_mov_b32 s5, 0x76543210                                   // 00000004A1AC: BE8500FF 76543210
	global_load_b64 v[26:27], v24, s[2:3] offset:24            // 00000004A1B4: DC560018 1A020018
	v_mov_b32_e32 v24, v25                                     // 00000004A1BC: 7E300319
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 00000004A1C0: BF8700A1
	v_permlanex16_b32 v24, v24, s5, 0xfedcba98                 // 00000004A1C4: D65C0018 03FC0B18 FEDCBA98
	s_waitcnt vmcnt(0)                                         // 00000004A1D0: BF8903F7
	v_mul_f32_e32 v24, v27, v24                                // 00000004A1D4: 1030311B
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004A1D8: BF870091
	v_cndmask_b32_e64 v24, v24, -v24, s0                       // 00000004A1DC: D5010018 40023118
	v_fmac_f32_e32 v24, v25, v26                               // 00000004A1E4: 56303519
	s_delay_alu instid0(VALU_DEP_1)                            // 00000004A1E8: BF870001
	v_mov_b32_e32 v25, v24                                     // 00000004A1EC: 7E320318
	s_or_b32 exec_lo, exec_lo, s4                              // 00000004A1F0: 8C7E047E
	v_mul_f32_e32 v24, v34, v28                                // 00000004A1F4: 10303922
	global_store_b32 v[32:33], v25, off offset:280             // 00000004A1F8: DC6A0118 007C1920
	s_and_saveexec_b32 s4, s1                                  // 00000004A200: BE842001
	s_cbranch_execz 18                                         // 00000004A204: BFA50012 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x1750>
	v_mov_b32_e32 v27, v24                                     // 00000004A208: 7E360318
	s_mov_b32 s5, 0x76543210                                   // 00000004A20C: BE8500FF 76543210
	s_delay_alu instid0(VALU_DEP_1) | instid1(SALU_CYCLE_1)    // 00000004A214: BF870481
	v_permlanex16_b32 v27, v27, s5, 0xfedcba98                 // 00000004A218: D65C001B 03FC0B1B FEDCBA98
	v_mov_b32_e32 v25, 0                                       // 00000004A224: 7E320280
	global_load_b64 v[25:26], v25, s[2:3] offset:32            // 00000004A228: DC560020 19020019
	s_waitcnt vmcnt(0)                                         // 00000004A230: BF8903F7
	v_mul_f32_e32 v26, v26, v27                                // 00000004A234: 1034371A
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004A238: BF870091
	v_cndmask_b32_e64 v26, v26, -v26, s0                       // 00000004A23C: D501001A 4002351A
	v_fmac_f32_e32 v26, v24, v25                               // 00000004A244: 56343318
	s_delay_alu instid0(VALU_DEP_1)                            // 00000004A248: BF870001
	v_mov_b32_e32 v24, v26                                     // 00000004A24C: 7E30031A
	s_or_b32 exec_lo, exec_lo, s4                              // 00000004A250: 8C7E047E
	v_mul_f32_e32 v25, v34, v29                                // 00000004A254: 10323B22
	global_store_b32 v[32:33], v24, off offset:288             // 00000004A258: DC6A0120 007C1820
	s_and_saveexec_b32 s4, s1                                  // 00000004A260: BE842001
	s_cbranch_execz 18                                         // 00000004A264: BFA50012 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x17b0>
	v_mov_b32_e32 v24, 0                                       // 00000004A268: 7E300280
	s_mov_b32 s5, 0x76543210                                   // 00000004A26C: BE8500FF 76543210
	global_load_b64 v[26:27], v24, s[2:3] offset:40            // 00000004A274: DC560028 1A020018
	v_mov_b32_e32 v24, v25                                     // 00000004A27C: 7E300319
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 00000004A280: BF8700A1
	v_permlanex16_b32 v24, v24, s5, 0xfedcba98                 // 00000004A284: D65C0018 03FC0B18 FEDCBA98
	s_waitcnt vmcnt(0)                                         // 00000004A290: BF8903F7
	v_mul_f32_e32 v24, v27, v24                                // 00000004A294: 1030311B
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004A298: BF870091
	v_cndmask_b32_e64 v24, v24, -v24, s0                       // 00000004A29C: D5010018 40023118
	v_fmac_f32_e32 v24, v25, v26                               // 00000004A2A4: 56303519
	s_delay_alu instid0(VALU_DEP_1)                            // 00000004A2A8: BF870001
	v_mov_b32_e32 v25, v24                                     // 00000004A2AC: 7E320318
	s_or_b32 exec_lo, exec_lo, s4                              // 00000004A2B0: 8C7E047E
	v_mul_f32_e32 v24, v34, v30                                // 00000004A2B4: 10303D22
	global_store_b32 v[32:33], v25, off offset:296             // 00000004A2B8: DC6A0128 007C1920
	s_and_saveexec_b32 s4, s1                                  // 00000004A2C0: BE842001
	s_cbranch_execz 18                                         // 00000004A2C4: BFA50012 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x1810>
	v_mov_b32_e32 v27, v24                                     // 00000004A2C8: 7E360318
	s_mov_b32 s5, 0x76543210                                   // 00000004A2CC: BE8500FF 76543210
	s_delay_alu instid0(VALU_DEP_1) | instid1(SALU_CYCLE_1)    // 00000004A2D4: BF870481
	v_permlanex16_b32 v27, v27, s5, 0xfedcba98                 // 00000004A2D8: D65C001B 03FC0B1B FEDCBA98
	v_mov_b32_e32 v25, 0                                       // 00000004A2E4: 7E320280
	global_load_b64 v[25:26], v25, s[2:3] offset:48            // 00000004A2E8: DC560030 19020019
	s_waitcnt vmcnt(0)                                         // 00000004A2F0: BF8903F7
	v_mul_f32_e32 v26, v26, v27                                // 00000004A2F4: 1034371A
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004A2F8: BF870091
	v_cndmask_b32_e64 v26, v26, -v26, s0                       // 00000004A2FC: D501001A 4002351A
	v_fmac_f32_e32 v26, v24, v25                               // 00000004A304: 56343318
	s_delay_alu instid0(VALU_DEP_1)                            // 00000004A308: BF870001
	v_mov_b32_e32 v24, v26                                     // 00000004A30C: 7E30031A
	s_or_b32 exec_lo, exec_lo, s4                              // 00000004A310: 8C7E047E
	v_mul_f32_e32 v25, v34, v31                                // 00000004A314: 10323F22
	global_store_b32 v[32:33], v24, off offset:304             // 00000004A318: DC6A0130 007C1820
	s_and_saveexec_b32 s4, s1                                  // 00000004A320: BE842001
	s_cbranch_execz 18                                         // 00000004A324: BFA50012 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x1870>
	v_mov_b32_e32 v24, 0                                       // 00000004A328: 7E300280
	s_mov_b32 s5, 0x76543210                                   // 00000004A32C: BE8500FF 76543210
	global_load_b64 v[26:27], v24, s[2:3] offset:56            // 00000004A334: DC560038 1A020018
	v_mov_b32_e32 v24, v25                                     // 00000004A33C: 7E300319
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 00000004A340: BF8700A1
	v_permlanex16_b32 v24, v24, s5, 0xfedcba98                 // 00000004A344: D65C0018 03FC0B18 FEDCBA98
	s_waitcnt vmcnt(0)                                         // 00000004A350: BF8903F7
	v_mul_f32_e32 v24, v27, v24                                // 00000004A354: 1030311B
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004A358: BF870091
	v_cndmask_b32_e64 v24, v24, -v24, s0                       // 00000004A35C: D5010018 40023118
	v_fmac_f32_e32 v24, v25, v26                               // 00000004A364: 56303519
	s_delay_alu instid0(VALU_DEP_1)                            // 00000004A368: BF870001
	v_mov_b32_e32 v25, v24                                     // 00000004A36C: 7E320318
	s_or_b32 exec_lo, exec_lo, s4                              // 00000004A370: 8C7E047E
	v_mul_f32_e32 v16, v34, v16                                // 00000004A374: 10202122
	global_store_b32 v[32:33], v25, off offset:312             // 00000004A378: DC6A0138 007C1920
	s_and_saveexec_b32 s4, s1                                  // 00000004A380: BE842001
	s_cbranch_execz 18                                         // 00000004A384: BFA50012 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x18d0>
	v_mov_b32_e32 v26, v16                                     // 00000004A388: 7E340310
	s_mov_b32 s5, 0x76543210                                   // 00000004A38C: BE8500FF 76543210
	s_delay_alu instid0(VALU_DEP_1) | instid1(SALU_CYCLE_1)    // 00000004A394: BF870481
	v_permlanex16_b32 v26, v26, s5, 0xfedcba98                 // 00000004A398: D65C001A 03FC0B1A FEDCBA98
	v_mov_b32_e32 v24, 0                                       // 00000004A3A4: 7E300280
	global_load_b64 v[24:25], v24, s[2:3] offset:64            // 00000004A3A8: DC560040 18020018
	s_waitcnt vmcnt(0)                                         // 00000004A3B0: BF8903F7
	v_mul_f32_e32 v25, v25, v26                                // 00000004A3B4: 10323519
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004A3B8: BF870091
	v_cndmask_b32_e64 v25, v25, -v25, s0                       // 00000004A3BC: D5010019 40023319
	v_fmac_f32_e32 v25, v16, v24                               // 00000004A3C4: 56323110
	s_delay_alu instid0(VALU_DEP_1)                            // 00000004A3C8: BF870001
	v_mov_b32_e32 v16, v25                                     // 00000004A3CC: 7E200319
	s_or_b32 exec_lo, exec_lo, s4                              // 00000004A3D0: 8C7E047E
	v_mul_f32_e32 v17, v34, v17                                // 00000004A3D4: 10222322
	global_store_b32 v[32:33], v16, off offset:320             // 00000004A3D8: DC6A0140 007C1020
	s_and_saveexec_b32 s4, s1                                  // 00000004A3E0: BE842001
	s_cbranch_execz 18                                         // 00000004A3E4: BFA50012 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x1930>
	v_mov_b32_e32 v16, 0                                       // 00000004A3E8: 7E200280
	s_mov_b32 s5, 0x76543210                                   // 00000004A3EC: BE8500FF 76543210
	global_load_b64 v[24:25], v16, s[2:3] offset:72            // 00000004A3F4: DC560048 18020010
	v_mov_b32_e32 v16, v17                                     // 00000004A3FC: 7E200311
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 00000004A400: BF8700A1
	v_permlanex16_b32 v16, v16, s5, 0xfedcba98                 // 00000004A404: D65C0010 03FC0B10 FEDCBA98
	s_waitcnt vmcnt(0)                                         // 00000004A410: BF8903F7
	v_mul_f32_e32 v16, v25, v16                                // 00000004A414: 10202119
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004A418: BF870091
	v_cndmask_b32_e64 v16, v16, -v16, s0                       // 00000004A41C: D5010010 40022110
	v_fmac_f32_e32 v16, v17, v24                               // 00000004A424: 56203111
	s_delay_alu instid0(VALU_DEP_1)                            // 00000004A428: BF870001
	v_mov_b32_e32 v17, v16                                     // 00000004A42C: 7E220310
	s_or_b32 exec_lo, exec_lo, s4                              // 00000004A430: 8C7E047E
	v_mul_f32_e32 v16, v34, v18                                // 00000004A434: 10202522
	global_store_b32 v[32:33], v17, off offset:328             // 00000004A438: DC6A0148 007C1120
	s_and_saveexec_b32 s4, s1                                  // 00000004A440: BE842001
	s_cbranch_execz 17                                         // 00000004A444: BFA50011 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x198c>
	v_dual_mov_b32 v17, 0 :: v_dual_mov_b32 v24, v16           // 00000004A448: CA100080 11180110
	s_mov_b32 s5, 0x76543210                                   // 00000004A450: BE8500FF 76543210
	global_load_b64 v[17:18], v17, s[2:3] offset:80            // 00000004A458: DC560050 11020011
	v_permlanex16_b32 v24, v24, s5, 0xfedcba98                 // 00000004A460: D65C0018 03FC0B18 FEDCBA98
	s_waitcnt vmcnt(0)                                         // 00000004A46C: BF8903F7
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004A470: BF870091
	v_mul_f32_e32 v18, v18, v24                                // 00000004A474: 10243112
	v_cndmask_b32_e64 v18, v18, -v18, s0                       // 00000004A478: D5010012 40022512
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004A480: BF870091
	v_fmac_f32_e32 v18, v16, v17                               // 00000004A484: 56242310
	v_mov_b32_e32 v16, v18                                     // 00000004A488: 7E200312
	s_or_b32 exec_lo, exec_lo, s4                              // 00000004A48C: 8C7E047E
	v_mul_f32_e32 v17, v34, v19                                // 00000004A490: 10222722
	global_store_b32 v[32:33], v16, off offset:336             // 00000004A494: DC6A0150 007C1020
	s_and_saveexec_b32 s4, s1                                  // 00000004A49C: BE842001
	s_cbranch_execz 18                                         // 00000004A4A0: BFA50012 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x19ec>
	v_mov_b32_e32 v16, 0                                       // 00000004A4A4: 7E200280
	s_mov_b32 s5, 0x76543210                                   // 00000004A4A8: BE8500FF 76543210
	global_load_b64 v[18:19], v16, s[2:3] offset:88            // 00000004A4B0: DC560058 12020010
	v_mov_b32_e32 v16, v17                                     // 00000004A4B8: 7E200311
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 00000004A4BC: BF8700A1
	v_permlanex16_b32 v16, v16, s5, 0xfedcba98                 // 00000004A4C0: D65C0010 03FC0B10 FEDCBA98
	s_waitcnt vmcnt(0)                                         // 00000004A4CC: BF8903F7
	v_mul_f32_e32 v16, v19, v16                                // 00000004A4D0: 10202113
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004A4D4: BF870091
	v_cndmask_b32_e64 v16, v16, -v16, s0                       // 00000004A4D8: D5010010 40022110
	v_fmac_f32_e32 v16, v17, v18                               // 00000004A4E0: 56202511
	s_delay_alu instid0(VALU_DEP_1)                            // 00000004A4E4: BF870001
	v_mov_b32_e32 v17, v16                                     // 00000004A4E8: 7E220310
	s_or_b32 exec_lo, exec_lo, s4                              // 00000004A4EC: 8C7E047E
	v_mul_f32_e32 v16, v34, v20                                // 00000004A4F0: 10202922
	global_store_b32 v[32:33], v17, off offset:344             // 00000004A4F4: DC6A0158 007C1120
	s_and_saveexec_b32 s4, s1                                  // 00000004A4FC: BE842001
	s_cbranch_execz 18                                         // 00000004A500: BFA50012 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x1a4c>
	v_mov_b32_e32 v19, v16                                     // 00000004A504: 7E260310
	s_mov_b32 s5, 0x76543210                                   // 00000004A508: BE8500FF 76543210
	s_delay_alu instid0(VALU_DEP_1) | instid1(SALU_CYCLE_1)    // 00000004A510: BF870481
	v_permlanex16_b32 v19, v19, s5, 0xfedcba98                 // 00000004A514: D65C0013 03FC0B13 FEDCBA98
	v_mov_b32_e32 v17, 0                                       // 00000004A520: 7E220280
	global_load_b64 v[17:18], v17, s[2:3] offset:96            // 00000004A524: DC560060 11020011
	s_waitcnt vmcnt(0)                                         // 00000004A52C: BF8903F7
	v_mul_f32_e32 v18, v18, v19                                // 00000004A530: 10242712
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004A534: BF870091
	v_cndmask_b32_e64 v18, v18, -v18, s0                       // 00000004A538: D5010012 40022512
	v_fmac_f32_e32 v18, v16, v17                               // 00000004A540: 56242310
	s_delay_alu instid0(VALU_DEP_1)                            // 00000004A544: BF870001
	v_mov_b32_e32 v16, v18                                     // 00000004A548: 7E200312
	s_or_b32 exec_lo, exec_lo, s4                              // 00000004A54C: 8C7E047E
	v_mul_f32_e32 v17, v34, v21                                // 00000004A550: 10222B22
	global_store_b32 v[32:33], v16, off offset:352             // 00000004A554: DC6A0160 007C1020
	s_and_saveexec_b32 s4, s1                                  // 00000004A55C: BE842001
	s_cbranch_execz 18                                         // 00000004A560: BFA50012 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x1aac>
	v_mov_b32_e32 v16, 0                                       // 00000004A564: 7E200280
	s_mov_b32 s5, 0x76543210                                   // 00000004A568: BE8500FF 76543210
	global_load_b64 v[18:19], v16, s[2:3] offset:104           // 00000004A570: DC560068 12020010
	v_mov_b32_e32 v16, v17                                     // 00000004A578: 7E200311
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 00000004A57C: BF8700A1
	v_permlanex16_b32 v16, v16, s5, 0xfedcba98                 // 00000004A580: D65C0010 03FC0B10 FEDCBA98
	s_waitcnt vmcnt(0)                                         // 00000004A58C: BF8903F7
	v_mul_f32_e32 v16, v19, v16                                // 00000004A590: 10202113
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004A594: BF870091
	v_cndmask_b32_e64 v16, v16, -v16, s0                       // 00000004A598: D5010010 40022110
	v_fmac_f32_e32 v16, v17, v18                               // 00000004A5A0: 56202511
	s_delay_alu instid0(VALU_DEP_1)                            // 00000004A5A4: BF870001
	v_mov_b32_e32 v17, v16                                     // 00000004A5A8: 7E220310
	s_or_b32 exec_lo, exec_lo, s4                              // 00000004A5AC: 8C7E047E
	v_mul_f32_e32 v16, v34, v22                                // 00000004A5B0: 10202D22
	global_store_b32 v[32:33], v17, off offset:360             // 00000004A5B4: DC6A0168 007C1120
	s_and_saveexec_b32 s4, s1                                  // 00000004A5BC: BE842001
	s_cbranch_execz 18                                         // 00000004A5C0: BFA50012 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x1b0c>
	v_mov_b32_e32 v19, v16                                     // 00000004A5C4: 7E260310
	s_mov_b32 s5, 0x76543210                                   // 00000004A5C8: BE8500FF 76543210
	s_delay_alu instid0(VALU_DEP_1) | instid1(SALU_CYCLE_1)    // 00000004A5D0: BF870481
	v_permlanex16_b32 v19, v19, s5, 0xfedcba98                 // 00000004A5D4: D65C0013 03FC0B13 FEDCBA98
	v_mov_b32_e32 v17, 0                                       // 00000004A5E0: 7E220280
	global_load_b64 v[17:18], v17, s[2:3] offset:112           // 00000004A5E4: DC560070 11020011
	s_waitcnt vmcnt(0)                                         // 00000004A5EC: BF8903F7
	v_mul_f32_e32 v18, v18, v19                                // 00000004A5F0: 10242712
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004A5F4: BF870091
	v_cndmask_b32_e64 v18, v18, -v18, s0                       // 00000004A5F8: D5010012 40022512
	v_fmac_f32_e32 v18, v16, v17                               // 00000004A600: 56242310
	s_delay_alu instid0(VALU_DEP_1)                            // 00000004A604: BF870001
	v_mov_b32_e32 v16, v18                                     // 00000004A608: 7E200312
	s_or_b32 exec_lo, exec_lo, s4                              // 00000004A60C: 8C7E047E
	v_mul_f32_e32 v17, v34, v23                                // 00000004A610: 10222F22
	global_store_b32 v[32:33], v16, off offset:368             // 00000004A614: DC6A0170 007C1020
	s_and_saveexec_b32 s4, s1                                  // 00000004A61C: BE842001
	s_cbranch_execz 18                                         // 00000004A620: BFA50012 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x1b6c>
	v_mov_b32_e32 v16, 0                                       // 00000004A624: 7E200280
	s_mov_b32 s5, 0x76543210                                   // 00000004A628: BE8500FF 76543210
	global_load_b64 v[18:19], v16, s[2:3] offset:120           // 00000004A630: DC560078 12020010
	v_mov_b32_e32 v16, v17                                     // 00000004A638: 7E200311
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 00000004A63C: BF8700A1
	v_permlanex16_b32 v16, v16, s5, 0xfedcba98                 // 00000004A640: D65C0010 03FC0B10 FEDCBA98
	s_waitcnt vmcnt(0)                                         // 00000004A64C: BF8903F7
	v_mul_f32_e32 v16, v19, v16                                // 00000004A650: 10202113
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004A654: BF870091
	v_cndmask_b32_e64 v16, v16, -v16, s0                       // 00000004A658: D5010010 40022110
	v_fmac_f32_e32 v16, v17, v18                               // 00000004A660: 56202511
	s_delay_alu instid0(VALU_DEP_1)                            // 00000004A664: BF870001
	v_mov_b32_e32 v17, v16                                     // 00000004A668: 7E220310
	s_or_b32 exec_lo, exec_lo, s4                              // 00000004A66C: 8C7E047E
	v_mul_f32_e32 v8, v34, v8                                  // 00000004A670: 10101122
	global_store_b32 v[32:33], v17, off offset:376             // 00000004A674: DC6A0178 007C1120
	s_and_saveexec_b32 s4, s1                                  // 00000004A67C: BE842001
	s_cbranch_execz 18                                         // 00000004A680: BFA50012 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x1bcc>
	v_mov_b32_e32 v18, v8                                      // 00000004A684: 7E240308
	s_mov_b32 s5, 0x76543210                                   // 00000004A688: BE8500FF 76543210
	s_delay_alu instid0(VALU_DEP_1) | instid1(SALU_CYCLE_1)    // 00000004A690: BF870481
	v_permlanex16_b32 v18, v18, s5, 0xfedcba98                 // 00000004A694: D65C0012 03FC0B12 FEDCBA98
	v_mov_b32_e32 v16, 0                                       // 00000004A6A0: 7E200280
	global_load_b64 v[16:17], v16, s[2:3] offset:128           // 00000004A6A4: DC560080 10020010
	s_waitcnt vmcnt(0)                                         // 00000004A6AC: BF8903F7
	v_mul_f32_e32 v17, v17, v18                                // 00000004A6B0: 10222511
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004A6B4: BF870091
	v_cndmask_b32_e64 v17, v17, -v17, s0                       // 00000004A6B8: D5010011 40022311
	v_fmac_f32_e32 v17, v8, v16                                // 00000004A6C0: 56222108
	s_delay_alu instid0(VALU_DEP_1)                            // 00000004A6C4: BF870001
	v_mov_b32_e32 v8, v17                                      // 00000004A6C8: 7E100311
	s_or_b32 exec_lo, exec_lo, s4                              // 00000004A6CC: 8C7E047E
	v_mul_f32_e32 v9, v34, v9                                  // 00000004A6D0: 10121322
	global_store_b32 v[32:33], v8, off offset:384              // 00000004A6D4: DC6A0180 007C0820
	s_and_saveexec_b32 s4, s1                                  // 00000004A6DC: BE842001
	s_cbranch_execz 18                                         // 00000004A6E0: BFA50012 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x1c2c>
	v_mov_b32_e32 v8, 0                                        // 00000004A6E4: 7E100280
	s_mov_b32 s5, 0x76543210                                   // 00000004A6E8: BE8500FF 76543210
	global_load_b64 v[16:17], v8, s[2:3] offset:136            // 00000004A6F0: DC560088 10020008
	v_mov_b32_e32 v8, v9                                       // 00000004A6F8: 7E100309
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 00000004A6FC: BF8700A1
	v_permlanex16_b32 v8, v8, s5, 0xfedcba98                   // 00000004A700: D65C0008 03FC0B08 FEDCBA98
	s_waitcnt vmcnt(0)                                         // 00000004A70C: BF8903F7
	v_mul_f32_e32 v8, v17, v8                                  // 00000004A710: 10101111
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004A714: BF870091
	v_cndmask_b32_e64 v8, v8, -v8, s0                          // 00000004A718: D5010008 40021108
	v_fmac_f32_e32 v8, v9, v16                                 // 00000004A720: 56102109
	s_delay_alu instid0(VALU_DEP_1)                            // 00000004A724: BF870001
	v_mov_b32_e32 v9, v8                                       // 00000004A728: 7E120308
	s_or_b32 exec_lo, exec_lo, s4                              // 00000004A72C: 8C7E047E
	v_mul_f32_e32 v8, v34, v10                                 // 00000004A730: 10101522
	global_store_b32 v[32:33], v9, off offset:392              // 00000004A734: DC6A0188 007C0920
	s_and_saveexec_b32 s4, s1                                  // 00000004A73C: BE842001
	s_cbranch_execz 17                                         // 00000004A740: BFA50011 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x1c88>
	v_dual_mov_b32 v9, 0 :: v_dual_mov_b32 v16, v8             // 00000004A744: CA100080 09100108
	s_mov_b32 s5, 0x76543210                                   // 00000004A74C: BE8500FF 76543210
	global_load_b64 v[9:10], v9, s[2:3] offset:144             // 00000004A754: DC560090 09020009
	v_permlanex16_b32 v16, v16, s5, 0xfedcba98                 // 00000004A75C: D65C0010 03FC0B10 FEDCBA98
	s_waitcnt vmcnt(0)                                         // 00000004A768: BF8903F7
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004A76C: BF870091
	v_mul_f32_e32 v10, v10, v16                                // 00000004A770: 1014210A
	v_cndmask_b32_e64 v10, v10, -v10, s0                       // 00000004A774: D501000A 4002150A
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004A77C: BF870091
	v_fmac_f32_e32 v10, v8, v9                                 // 00000004A780: 56141308
	v_mov_b32_e32 v8, v10                                      // 00000004A784: 7E10030A
	s_or_b32 exec_lo, exec_lo, s4                              // 00000004A788: 8C7E047E
	v_mul_f32_e32 v9, v34, v11                                 // 00000004A78C: 10121722
	global_store_b32 v[32:33], v8, off offset:400              // 00000004A790: DC6A0190 007C0820
	s_and_saveexec_b32 s4, s1                                  // 00000004A798: BE842001
	s_cbranch_execz 18                                         // 00000004A79C: BFA50012 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x1ce8>
	v_mov_b32_e32 v8, 0                                        // 00000004A7A0: 7E100280
	s_mov_b32 s5, 0x76543210                                   // 00000004A7A4: BE8500FF 76543210
	global_load_b64 v[10:11], v8, s[2:3] offset:152            // 00000004A7AC: DC560098 0A020008
	v_mov_b32_e32 v8, v9                                       // 00000004A7B4: 7E100309
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 00000004A7B8: BF8700A1
	v_permlanex16_b32 v8, v8, s5, 0xfedcba98                   // 00000004A7BC: D65C0008 03FC0B08 FEDCBA98
	s_waitcnt vmcnt(0)                                         // 00000004A7C8: BF8903F7
	v_mul_f32_e32 v8, v11, v8                                  // 00000004A7CC: 1010110B
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004A7D0: BF870091
	v_cndmask_b32_e64 v8, v8, -v8, s0                          // 00000004A7D4: D5010008 40021108
	v_fmac_f32_e32 v8, v9, v10                                 // 00000004A7DC: 56101509
	s_delay_alu instid0(VALU_DEP_1)                            // 00000004A7E0: BF870001
	v_mov_b32_e32 v9, v8                                       // 00000004A7E4: 7E120308
	s_or_b32 exec_lo, exec_lo, s4                              // 00000004A7E8: 8C7E047E
	v_mul_f32_e32 v8, v34, v12                                 // 00000004A7EC: 10101922
	global_store_b32 v[32:33], v9, off offset:408              // 00000004A7F0: DC6A0198 007C0920
	s_and_saveexec_b32 s4, s1                                  // 00000004A7F8: BE842001
	s_cbranch_execz 18                                         // 00000004A7FC: BFA50012 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x1d48>
	v_mov_b32_e32 v11, v8                                      // 00000004A800: 7E160308
	s_mov_b32 s5, 0x76543210                                   // 00000004A804: BE8500FF 76543210
	s_delay_alu instid0(VALU_DEP_1) | instid1(SALU_CYCLE_1)    // 00000004A80C: BF870481
	v_permlanex16_b32 v11, v11, s5, 0xfedcba98                 // 00000004A810: D65C000B 03FC0B0B FEDCBA98
	v_mov_b32_e32 v9, 0                                        // 00000004A81C: 7E120280
	global_load_b64 v[9:10], v9, s[2:3] offset:160             // 00000004A820: DC5600A0 09020009
	s_waitcnt vmcnt(0)                                         // 00000004A828: BF8903F7
	v_mul_f32_e32 v10, v10, v11                                // 00000004A82C: 1014170A
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004A830: BF870091
	v_cndmask_b32_e64 v10, v10, -v10, s0                       // 00000004A834: D501000A 4002150A
	v_fmac_f32_e32 v10, v8, v9                                 // 00000004A83C: 56141308
	s_delay_alu instid0(VALU_DEP_1)                            // 00000004A840: BF870001
	v_mov_b32_e32 v8, v10                                      // 00000004A844: 7E10030A
	s_or_b32 exec_lo, exec_lo, s4                              // 00000004A848: 8C7E047E
	v_mul_f32_e32 v9, v34, v13                                 // 00000004A84C: 10121B22
	global_store_b32 v[32:33], v8, off offset:416              // 00000004A850: DC6A01A0 007C0820
	s_and_saveexec_b32 s4, s1                                  // 00000004A858: BE842001
	s_cbranch_execz 18                                         // 00000004A85C: BFA50012 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x1da8>
	v_mov_b32_e32 v8, 0                                        // 00000004A860: 7E100280
	s_mov_b32 s5, 0x76543210                                   // 00000004A864: BE8500FF 76543210
	global_load_b64 v[10:11], v8, s[2:3] offset:168            // 00000004A86C: DC5600A8 0A020008
	v_mov_b32_e32 v8, v9                                       // 00000004A874: 7E100309
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 00000004A878: BF8700A1
	v_permlanex16_b32 v8, v8, s5, 0xfedcba98                   // 00000004A87C: D65C0008 03FC0B08 FEDCBA98
	s_waitcnt vmcnt(0)                                         // 00000004A888: BF8903F7
	v_mul_f32_e32 v8, v11, v8                                  // 00000004A88C: 1010110B
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004A890: BF870091
	v_cndmask_b32_e64 v8, v8, -v8, s0                          // 00000004A894: D5010008 40021108
	v_fmac_f32_e32 v8, v9, v10                                 // 00000004A89C: 56101509
	s_delay_alu instid0(VALU_DEP_1)                            // 00000004A8A0: BF870001
	v_mov_b32_e32 v9, v8                                       // 00000004A8A4: 7E120308
	s_or_b32 exec_lo, exec_lo, s4                              // 00000004A8A8: 8C7E047E
	v_mul_f32_e32 v8, v34, v14                                 // 00000004A8AC: 10101D22
	global_store_b32 v[32:33], v9, off offset:424              // 00000004A8B0: DC6A01A8 007C0920
	s_and_saveexec_b32 s4, s1                                  // 00000004A8B8: BE842001
	s_cbranch_execz 18                                         // 00000004A8BC: BFA50012 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x1e08>
	v_mov_b32_e32 v11, v8                                      // 00000004A8C0: 7E160308
	s_mov_b32 s5, 0x76543210                                   // 00000004A8C4: BE8500FF 76543210
	s_delay_alu instid0(VALU_DEP_1) | instid1(SALU_CYCLE_1)    // 00000004A8CC: BF870481
	v_permlanex16_b32 v11, v11, s5, 0xfedcba98                 // 00000004A8D0: D65C000B 03FC0B0B FEDCBA98
	v_mov_b32_e32 v9, 0                                        // 00000004A8DC: 7E120280
	global_load_b64 v[9:10], v9, s[2:3] offset:176             // 00000004A8E0: DC5600B0 09020009
	s_waitcnt vmcnt(0)                                         // 00000004A8E8: BF8903F7
	v_mul_f32_e32 v10, v10, v11                                // 00000004A8EC: 1014170A
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004A8F0: BF870091
	v_cndmask_b32_e64 v10, v10, -v10, s0                       // 00000004A8F4: D501000A 4002150A
	v_fmac_f32_e32 v10, v8, v9                                 // 00000004A8FC: 56141308
	s_delay_alu instid0(VALU_DEP_1)                            // 00000004A900: BF870001
	v_mov_b32_e32 v8, v10                                      // 00000004A904: 7E10030A
	s_or_b32 exec_lo, exec_lo, s4                              // 00000004A908: 8C7E047E
	v_mul_f32_e32 v9, v34, v15                                 // 00000004A90C: 10121F22
	global_store_b32 v[32:33], v8, off offset:432              // 00000004A910: DC6A01B0 007C0820
	s_and_saveexec_b32 s4, s1                                  // 00000004A918: BE842001
	s_cbranch_execz 18                                         // 00000004A91C: BFA50012 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x1e68>
	v_mov_b32_e32 v8, 0                                        // 00000004A920: 7E100280
	s_mov_b32 s5, 0x76543210                                   // 00000004A924: BE8500FF 76543210
	global_load_b64 v[10:11], v8, s[2:3] offset:184            // 00000004A92C: DC5600B8 0A020008
	v_mov_b32_e32 v8, v9                                       // 00000004A934: 7E100309
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 00000004A938: BF8700A1
	v_permlanex16_b32 v8, v8, s5, 0xfedcba98                   // 00000004A93C: D65C0008 03FC0B08 FEDCBA98
	s_waitcnt vmcnt(0)                                         // 00000004A948: BF8903F7
	v_mul_f32_e32 v8, v11, v8                                  // 00000004A94C: 1010110B
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004A950: BF870091
	v_cndmask_b32_e64 v8, v8, -v8, s0                          // 00000004A954: D5010008 40021108
	v_fmac_f32_e32 v8, v9, v10                                 // 00000004A95C: 56101509
	s_delay_alu instid0(VALU_DEP_1)                            // 00000004A960: BF870001
	v_mov_b32_e32 v9, v8                                       // 00000004A964: 7E120308
	s_or_b32 exec_lo, exec_lo, s4                              // 00000004A968: 8C7E047E
	v_mul_f32_e32 v0, v34, v0                                  // 00000004A96C: 10000122
	global_store_b32 v[32:33], v9, off offset:440              // 00000004A970: DC6A01B8 007C0920
	s_and_saveexec_b32 s4, s1                                  // 00000004A978: BE842001
	s_cbranch_execz 18                                         // 00000004A97C: BFA50012 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x1ec8>
	v_mov_b32_e32 v10, v0                                      // 00000004A980: 7E140300
	s_mov_b32 s5, 0x76543210                                   // 00000004A984: BE8500FF 76543210
	s_delay_alu instid0(VALU_DEP_1) | instid1(SALU_CYCLE_1)    // 00000004A98C: BF870481
	v_permlanex16_b32 v10, v10, s5, 0xfedcba98                 // 00000004A990: D65C000A 03FC0B0A FEDCBA98
	v_mov_b32_e32 v8, 0                                        // 00000004A99C: 7E100280
	global_load_b64 v[8:9], v8, s[2:3] offset:192              // 00000004A9A0: DC5600C0 08020008
	s_waitcnt vmcnt(0)                                         // 00000004A9A8: BF8903F7
	v_mul_f32_e32 v9, v9, v10                                  // 00000004A9AC: 10121509
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004A9B0: BF870091
	v_cndmask_b32_e64 v9, v9, -v9, s0                          // 00000004A9B4: D5010009 40021309
	v_fmac_f32_e32 v9, v0, v8                                  // 00000004A9BC: 56121100
	s_delay_alu instid0(VALU_DEP_1)                            // 00000004A9C0: BF870001
	v_mov_b32_e32 v0, v9                                       // 00000004A9C4: 7E000309
	s_or_b32 exec_lo, exec_lo, s4                              // 00000004A9C8: 8C7E047E
	v_mul_f32_e32 v1, v34, v1                                  // 00000004A9CC: 10020322
	global_store_b32 v[32:33], v0, off offset:448              // 00000004A9D0: DC6A01C0 007C0020
	s_and_saveexec_b32 s4, s1                                  // 00000004A9D8: BE842001
	s_cbranch_execz 18                                         // 00000004A9DC: BFA50012 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x1f28>
	v_mov_b32_e32 v0, 0                                        // 00000004A9E0: 7E000280
	s_mov_b32 s5, 0x76543210                                   // 00000004A9E4: BE8500FF 76543210
	global_load_b64 v[8:9], v0, s[2:3] offset:200              // 00000004A9EC: DC5600C8 08020000
	v_mov_b32_e32 v0, v1                                       // 00000004A9F4: 7E000301
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 00000004A9F8: BF8700A1
	v_permlanex16_b32 v0, v0, s5, 0xfedcba98                   // 00000004A9FC: D65C0000 03FC0B00 FEDCBA98
	s_waitcnt vmcnt(0)                                         // 00000004AA08: BF8903F7
	v_mul_f32_e32 v0, v9, v0                                   // 00000004AA0C: 10000109
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004AA10: BF870091
	v_cndmask_b32_e64 v0, v0, -v0, s0                          // 00000004AA14: D5010000 40020100
	v_fmac_f32_e32 v0, v1, v8                                  // 00000004AA1C: 56001101
	s_delay_alu instid0(VALU_DEP_1)                            // 00000004AA20: BF870001
	v_mov_b32_e32 v1, v0                                       // 00000004AA24: 7E020300
	s_or_b32 exec_lo, exec_lo, s4                              // 00000004AA28: 8C7E047E
	v_mul_f32_e32 v0, v34, v2                                  // 00000004AA2C: 10000522
	global_store_b32 v[32:33], v1, off offset:456              // 00000004AA30: DC6A01C8 007C0120
	s_and_saveexec_b32 s4, s1                                  // 00000004AA38: BE842001
	s_cbranch_execz 17                                         // 00000004AA3C: BFA50011 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x1f84>
	v_dual_mov_b32 v1, 0 :: v_dual_mov_b32 v8, v0              // 00000004AA40: CA100080 01080100
	s_mov_b32 s5, 0x76543210                                   // 00000004AA48: BE8500FF 76543210
	global_load_b64 v[1:2], v1, s[2:3] offset:208              // 00000004AA50: DC5600D0 01020001
	v_permlanex16_b32 v8, v8, s5, 0xfedcba98                   // 00000004AA58: D65C0008 03FC0B08 FEDCBA98
	s_waitcnt vmcnt(0)                                         // 00000004AA64: BF8903F7
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004AA68: BF870091
	v_mul_f32_e32 v2, v2, v8                                   // 00000004AA6C: 10041102
	v_cndmask_b32_e64 v2, v2, -v2, s0                          // 00000004AA70: D5010002 40020502
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004AA78: BF870091
	v_fmac_f32_e32 v2, v0, v1                                  // 00000004AA7C: 56040300
	v_mov_b32_e32 v0, v2                                       // 00000004AA80: 7E000302
	s_or_b32 exec_lo, exec_lo, s4                              // 00000004AA84: 8C7E047E
	v_mul_f32_e32 v1, v34, v3                                  // 00000004AA88: 10020722
	global_store_b32 v[32:33], v0, off offset:464              // 00000004AA8C: DC6A01D0 007C0020
	s_and_saveexec_b32 s4, s1                                  // 00000004AA94: BE842001
	s_cbranch_execz 18                                         // 00000004AA98: BFA50012 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x1fe4>
	v_mov_b32_e32 v0, 0                                        // 00000004AA9C: 7E000280
	s_mov_b32 s5, 0x76543210                                   // 00000004AAA0: BE8500FF 76543210
	global_load_b64 v[2:3], v0, s[2:3] offset:216              // 00000004AAA8: DC5600D8 02020000
	v_mov_b32_e32 v0, v1                                       // 00000004AAB0: 7E000301
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 00000004AAB4: BF8700A1
	v_permlanex16_b32 v0, v0, s5, 0xfedcba98                   // 00000004AAB8: D65C0000 03FC0B00 FEDCBA98
	s_waitcnt vmcnt(0)                                         // 00000004AAC4: BF8903F7
	v_mul_f32_e32 v0, v3, v0                                   // 00000004AAC8: 10000103
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004AACC: BF870091
	v_cndmask_b32_e64 v0, v0, -v0, s0                          // 00000004AAD0: D5010000 40020100
	v_fmac_f32_e32 v0, v1, v2                                  // 00000004AAD8: 56000501
	s_delay_alu instid0(VALU_DEP_1)                            // 00000004AADC: BF870001
	v_mov_b32_e32 v1, v0                                       // 00000004AAE0: 7E020300
	s_or_b32 exec_lo, exec_lo, s4                              // 00000004AAE4: 8C7E047E
	v_mul_f32_e32 v0, v34, v4                                  // 00000004AAE8: 10000922
	global_store_b32 v[32:33], v1, off offset:472              // 00000004AAEC: DC6A01D8 007C0120
	s_and_saveexec_b32 s4, s1                                  // 00000004AAF4: BE842001
	s_cbranch_execz 18                                         // 00000004AAF8: BFA50012 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x2044>
	v_mov_b32_e32 v3, v0                                       // 00000004AAFC: 7E060300
	s_mov_b32 s5, 0x76543210                                   // 00000004AB00: BE8500FF 76543210
	s_delay_alu instid0(VALU_DEP_1) | instid1(SALU_CYCLE_1)    // 00000004AB08: BF870481
	v_permlanex16_b32 v3, v3, s5, 0xfedcba98                   // 00000004AB0C: D65C0003 03FC0B03 FEDCBA98
	v_mov_b32_e32 v1, 0                                        // 00000004AB18: 7E020280
	global_load_b64 v[1:2], v1, s[2:3] offset:224              // 00000004AB1C: DC5600E0 01020001
	s_waitcnt vmcnt(0)                                         // 00000004AB24: BF8903F7
	v_mul_f32_e32 v2, v2, v3                                   // 00000004AB28: 10040702
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004AB2C: BF870091
	v_cndmask_b32_e64 v2, v2, -v2, s0                          // 00000004AB30: D5010002 40020502
	v_fmac_f32_e32 v2, v0, v1                                  // 00000004AB38: 56040300
	s_delay_alu instid0(VALU_DEP_1)                            // 00000004AB3C: BF870001
	v_mov_b32_e32 v0, v2                                       // 00000004AB40: 7E000302
	s_or_b32 exec_lo, exec_lo, s4                              // 00000004AB44: 8C7E047E
	v_mul_f32_e32 v1, v34, v5                                  // 00000004AB48: 10020B22
	global_store_b32 v[32:33], v0, off offset:480              // 00000004AB4C: DC6A01E0 007C0020
	s_and_saveexec_b32 s4, s1                                  // 00000004AB54: BE842001
	s_cbranch_execz 18                                         // 00000004AB58: BFA50012 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x20a4>
	v_mov_b32_e32 v0, 0                                        // 00000004AB5C: 7E000280
	s_mov_b32 s5, 0x76543210                                   // 00000004AB60: BE8500FF 76543210
	global_load_b64 v[2:3], v0, s[2:3] offset:232              // 00000004AB68: DC5600E8 02020000
	v_mov_b32_e32 v0, v1                                       // 00000004AB70: 7E000301
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 00000004AB74: BF8700A1
	v_permlanex16_b32 v0, v0, s5, 0xfedcba98                   // 00000004AB78: D65C0000 03FC0B00 FEDCBA98
	s_waitcnt vmcnt(0)                                         // 00000004AB84: BF8903F7
	v_mul_f32_e32 v0, v3, v0                                   // 00000004AB88: 10000103
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004AB8C: BF870091
	v_cndmask_b32_e64 v0, v0, -v0, s0                          // 00000004AB90: D5010000 40020100
	v_fmac_f32_e32 v0, v1, v2                                  // 00000004AB98: 56000501
	s_delay_alu instid0(VALU_DEP_1)                            // 00000004AB9C: BF870001
	v_mov_b32_e32 v1, v0                                       // 00000004ABA0: 7E020300
	s_or_b32 exec_lo, exec_lo, s4                              // 00000004ABA4: 8C7E047E
	v_mul_f32_e32 v0, v34, v6                                  // 00000004ABA8: 10000D22
	global_store_b32 v[32:33], v1, off offset:488              // 00000004ABAC: DC6A01E8 007C0120
	s_and_saveexec_b32 s4, s1                                  // 00000004ABB4: BE842001
	s_cbranch_execz 18                                         // 00000004ABB8: BFA50012 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x2104>
	v_mov_b32_e32 v3, v0                                       // 00000004ABBC: 7E060300
	s_mov_b32 s5, 0x76543210                                   // 00000004ABC0: BE8500FF 76543210
	s_delay_alu instid0(VALU_DEP_1) | instid1(SALU_CYCLE_1)    // 00000004ABC8: BF870481
	v_permlanex16_b32 v3, v3, s5, 0xfedcba98                   // 00000004ABCC: D65C0003 03FC0B03 FEDCBA98
	v_mov_b32_e32 v1, 0                                        // 00000004ABD8: 7E020280
	global_load_b64 v[1:2], v1, s[2:3] offset:240              // 00000004ABDC: DC5600F0 01020001
	s_waitcnt vmcnt(0)                                         // 00000004ABE4: BF8903F7
	v_mul_f32_e32 v2, v2, v3                                   // 00000004ABE8: 10040702
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004ABEC: BF870091
	v_cndmask_b32_e64 v2, v2, -v2, s0                          // 00000004ABF0: D5010002 40020502
	v_fmac_f32_e32 v2, v0, v1                                  // 00000004ABF8: 56040300
	s_delay_alu instid0(VALU_DEP_1)                            // 00000004ABFC: BF870001
	v_mov_b32_e32 v0, v2                                       // 00000004AC00: 7E000302
	s_or_b32 exec_lo, exec_lo, s4                              // 00000004AC04: 8C7E047E
	v_mul_f32_e32 v1, v34, v7                                  // 00000004AC08: 10020F22
	global_store_b32 v[32:33], v0, off offset:496              // 00000004AC0C: DC6A01F0 007C0020
	s_and_saveexec_b32 s4, s1                                  // 00000004AC14: BE842001
	s_cbranch_execz 18                                         // 00000004AC18: BFA50012 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKfS6_+0x2164>
	v_mov_b32_e32 v0, 0                                        // 00000004AC1C: 7E000280
	s_mov_b32 s1, 0x76543210                                   // 00000004AC20: BE8100FF 76543210
	global_load_b64 v[2:3], v0, s[2:3] offset:248              // 00000004AC28: DC5600F8 02020000
	v_mov_b32_e32 v0, v1                                       // 00000004AC30: 7E000301
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 00000004AC34: BF8700A1
	v_permlanex16_b32 v0, v0, s1, 0xfedcba98                   // 00000004AC38: D65C0000 03FC0300 FEDCBA98
	s_waitcnt vmcnt(0)                                         // 00000004AC44: BF8903F7
	v_mul_f32_e32 v0, v3, v0                                   // 00000004AC48: 10000103
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004AC4C: BF870091
	v_cndmask_b32_e64 v0, v0, -v0, s0                          // 00000004AC50: D5010000 40020100
	v_fmac_f32_e32 v0, v1, v2                                  // 00000004AC58: 56000501
	s_delay_alu instid0(VALU_DEP_1)                            // 00000004AC5C: BF870001
	v_mov_b32_e32 v1, v0                                       // 00000004AC60: 7E020300
	s_or_b32 exec_lo, exec_lo, s4                              // 00000004AC64: 8C7E047E
	global_store_b32 v[32:33], v1, off offset:504              // 00000004AC68: DC6A01F8 007C0120
	s_nop 0                                                    // 00000004AC70: BF800000
	s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)                       // 00000004AC74: BFB60003
	s_endpgm                                                   // 00000004AC78: BFB00000
	s_nop 0                                                    // 00000004AC7C: BF800000
	s_nop 0                                                    // 00000004AC80: BF800000
	s_nop 0                                                    // 00000004AC84: BF800000
	s_nop 0                                                    // 00000004AC88: BF800000
	s_nop 0                                                    // 00000004AC8C: BF800000
	s_nop 0                                                    // 00000004AC90: BF800000
	s_nop 0                                                    // 00000004AC94: BF800000
	s_nop 0                                                    // 00000004AC98: BF800000
	s_nop 0                                                    // 00000004AC9C: BF800000
	s_nop 0                                                    // 00000004ACA0: BF800000
	s_nop 0                                                    // 00000004ACA4: BF800000
	s_nop 0                                                    // 00000004ACA8: BF800000
	s_nop 0                                                    // 00000004ACAC: BF800000
	s_nop 0                                                    // 00000004ACB0: BF800000
	s_nop 0                                                    // 00000004ACB4: BF800000
	s_nop 0                                                    // 00000004ACB8: BF800000
	s_nop 0                                                    // 00000004ACBC: BF800000
	s_nop 0                                                    // 00000004ACC0: BF800000
	s_nop 0                                                    // 00000004ACC4: BF800000
	s_nop 0                                                    // 00000004ACC8: BF800000
	s_nop 0                                                    // 00000004ACCC: BF800000
	s_nop 0                                                    // 00000004ACD0: BF800000
	s_nop 0                                                    // 00000004ACD4: BF800000
	s_nop 0                                                    // 00000004ACD8: BF800000
	s_nop 0                                                    // 00000004ACDC: BF800000
	s_nop 0                                                    // 00000004ACE0: BF800000
	s_nop 0                                                    // 00000004ACE4: BF800000
	s_nop 0                                                    // 00000004ACE8: BF800000
	s_nop 0                                                    // 00000004ACEC: BF800000
	s_nop 0                                                    // 00000004ACF0: BF800000
	s_nop 0                                                    // 00000004ACF4: BF800000
	s_nop 0                                                    // 00000004ACF8: BF800000
	s_nop 0                                                    // 00000004ACFC: BF800000
