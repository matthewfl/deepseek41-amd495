
/home/llm-server/.cache/ds41-runs/ds41-fused64-id-hoist-fixed/gfx1151.hsaco:	file format elf64-amdgpu

Disassembly of section .text:

0000000000048b00 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKf>:
	s_load_b256 s[16:23], s[0:1], 0x20                         // 000000048B00: F40C0400 F8000020
	s_lshl_b32 s4, s2, 2                                       // 000000048B08: 84048202
	v_lshrrev_b32_e32 v4, 7, v0                                // 000000048B0C: 32080087
	s_ashr_i32 s5, s4, 31                                      // 000000048B10: 86059F04
	v_and_b32_e32 v3, 15, v0                                   // 000000048B14: 3606008F
	s_lshl_b64 s[4:5], s[4:5], 2                               // 000000048B18: 84848204
	s_load_b256 s[8:15], s[0:1], null                          // 000000048B1C: F40C0200 F8000000
	v_lshlrev_b32_e32 v1, 2, v0                                // 000000048B24: 30020082
	s_load_b64 s[0:1], s[0:1], 0x40                            // 000000048B28: F4040000 F8000040
	v_lshl_or_b32 v150, v4, 4, v3                              // 000000048B30: D6560096 040D0904
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000048B38: BF870092
	v_and_b32_e32 v149, 0x180, v1                              // 000000048B3C: 372A02FF 00000180
	v_lshlrev_b32_e32 v5, 1, v149                              // 000000048B44: 300B2A81
	s_waitcnt lgkmcnt(0)                                       // 000000048B48: BF89FC07
	s_add_i32 s3, s20, -1                                      // 000000048B4C: 8103C114
	v_mad_i64_i32 v[1:2], null, v150, s20, 0                   // 000000048B50: D6FF7C01 02002996
	s_min_i32 s6, s2, s3                                       // 000000048B58: 89060302
	s_add_u32 s4, s18, s4                                      // 000000048B5C: 80040412
	s_addc_u32 s5, s19, s5                                     // 000000048B60: 82050513
	s_ashr_i32 s3, s2, 31                                      // 000000048B64: 86039F02
	s_load_b64 s[18:19], s[4:5], null                          // 000000048B68: F4040482 F8000000
	s_lshl_b64 s[24:25], s[2:3], 2                             // 000000048B70: 84988202
	v_lshlrev_b64 v[1:2], 10, v[1:2]                           // 000000048B74: D73C0001 0002028A
	s_waitcnt lgkmcnt(0)                                       // 000000048B7C: BF89FC07
	s_sub_i32 s4, s19, s18                                     // 000000048B80: 81841213
	s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)// 000000048B84: BF870499
	s_max_i32 s4, s4, -1                                       // 000000048B88: 8A04C104
	s_add_i32 s4, s4, 1                                        // 000000048B8C: 81048104
	s_add_u32 s16, s16, s24                                    // 000000048B90: 80101810
	s_addc_u32 s17, s17, s25                                   // 000000048B94: 82111911
	s_ashr_i32 s7, s6, 31                                      // 000000048B98: 86079F06
	s_lshl_b64 s[24:25], s[2:3], 11                            // 000000048B9C: 84988B02
	s_lshl_b64 s[6:7], s[6:7], 10                              // 000000048BA0: 84868A06
	s_delay_alu instid0(SALU_CYCLE_1) | instskip(SKIP_2) | instid1(VALU_DEP_1)// 000000048BA4: BF8700B9
	s_add_u32 s5, s10, s6                                      // 000000048BA8: 8005060A
	s_addc_u32 s6, s11, s7                                     // 000000048BAC: 8206070B
	v_add_co_u32 v1, vcc_lo, s5, v1                            // 000000048BB0: D7006A01 00020205
	v_add_co_ci_u32_e64 v2, null, s6, v2, vcc_lo               // 000000048BB8: D5207C02 01AA0406
	s_min_u32 s11, s4, 0x80                                    // 000000048BC0: 898BFF04 00000080
	v_add_co_u32 v1, vcc_lo, v1, v5                            // 000000048BC8: D7006A01 00020B01
	s_delay_alu instid0(VALU_DEP_1)                            // 000000048BD0: BF870001
	v_add_co_ci_u32_e64 v2, null, 0, v2, vcc_lo                // 000000048BD4: D5207C02 01AA0480
	v_lshlrev_b32_e32 v5, 2, v150                              // 000000048BDC: 300B2C82
	s_clause 0xf                                               // 000000048BE0: BF85000F
	global_load_b128 v[20:23], v[1:2], off offset:48           // 000000048BE4: DC5E0030 147C0001
	global_load_b128 v[16:19], v[1:2], off offset:32           // 000000048BEC: DC5E0020 107C0001
	global_load_b128 v[28:31], v[1:2], off offset:16           // 000000048BF4: DC5E0010 1C7C0001
	global_load_b128 v[24:27], v[1:2], off                     // 000000048BFC: DC5E0000 187C0001
	global_load_b128 v[36:39], v[1:2], off offset:112          // 000000048C04: DC5E0070 247C0001
	global_load_b128 v[32:35], v[1:2], off offset:96           // 000000048C0C: DC5E0060 207C0001
	global_load_b128 v[44:47], v[1:2], off offset:80           // 000000048C14: DC5E0050 2C7C0001
	global_load_b128 v[40:43], v[1:2], off offset:64           // 000000048C1C: DC5E0040 287C0001
	global_load_b128 v[52:55], v[1:2], off offset:176          // 000000048C24: DC5E00B0 347C0001
	global_load_b128 v[48:51], v[1:2], off offset:160          // 000000048C2C: DC5E00A0 307C0001
	global_load_b128 v[60:63], v[1:2], off offset:144          // 000000048C34: DC5E0090 3C7C0001
	global_load_b128 v[56:59], v[1:2], off offset:128          // 000000048C3C: DC5E0080 387C0001
	global_load_b128 v[68:71], v[1:2], off offset:240          // 000000048C44: DC5E00F0 447C0001
	global_load_b128 v[64:67], v[1:2], off offset:224          // 000000048C4C: DC5E00E0 407C0001
	global_load_b128 v[76:79], v[1:2], off offset:208          // 000000048C54: DC5E00D0 4C7C0001
	global_load_b128 v[72:75], v[1:2], off offset:192          // 000000048C5C: DC5E00C0 487C0001
	global_load_b32 v5, v5, s[0:1]                             // 000000048C64: DC520000 05000005
	s_load_b32 s0, s[16:17], null                              // 000000048C6C: F4000008 F8000000
	s_waitcnt lgkmcnt(0)                                       // 000000048C74: BF89FC07
	v_med3_i32 v1, s0, 0, 0x200                                // 000000048C78: D6200001 03FD0000 00000200
	s_delay_alu instid0(VALU_DEP_1)                            // 000000048C84: BF870001
	v_readfirstlane_b32 s0, v1                                 // 000000048C88: 7E000501
	s_add_i32 s16, s11, s0                                     // 000000048C8C: 8110000B
	s_add_u32 s6, s14, s24                                     // 000000048C90: 8006180E
	s_addc_u32 s7, s15, s25                                    // 000000048C94: 8207190F
	s_cmp_lg_u32 s16, 0                                        // 000000048C98: BF078010
	s_cselect_b32 s1, -1, 0                                    // 000000048C9C: 980180C1
	s_cmp_eq_u32 s16, 0                                        // 000000048CA0: BF068010
	s_cbranch_scc1 86                                          // 000000048CA4: BFA20056 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKf+0x300>
	v_mov_b32_e32 v1, -1                                       // 000000048CA8: 7E0202C1
	s_mov_b32 s0, exec_lo                                      // 000000048CAC: BE80007E
	v_cmpx_gt_u32_e64 s16, v3                                  // 000000048CB0: D4CC007E 00020610
	s_cbranch_execz 15                                         // 000000048CB8: BFA5000F <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKf+0x1f8>
	v_cmp_le_u32_e32 vcc_lo, s4, v3                            // 000000048CBC: 7C960604
	s_and_saveexec_b32 s4, vcc_lo                              // 000000048CC0: BE84206A
	s_delay_alu instid0(SALU_CYCLE_1)                          // 000000048CC4: BF870009
	s_xor_b32 s4, exec_lo, s4                                  // 000000048CC8: 8D04047E
	s_cbranch_execz 5                                          // 000000048CCC: BFA50005 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKf+0x1e4>
	v_subrev_nc_u32_e32 v1, s11, v3                            // 000000048CD0: 4E02060B
	s_delay_alu instid0(VALU_DEP_1)                            // 000000048CD4: BF870001
	v_lshlrev_b32_e32 v1, 2, v1                                // 000000048CD8: 30020282
	global_load_b32 v1, v1, s[6:7]                             // 000000048CDC: DC520000 01060001
	s_and_not1_saveexec_b32 s4, s4                             // 000000048CE4: BE843004
	s_cbranch_execz 2                                          // 000000048CE8: BFA50002 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKf+0x1f4>
	s_waitcnt vmcnt(0)                                         // 000000048CEC: BF8903F7
	v_add_nc_u32_e32 v1, s18, v3                               // 000000048CF0: 4A020612
	s_or_b32 exec_lo, exec_lo, s4                              // 000000048CF4: 8C7E047E
	s_delay_alu instid0(SALU_CYCLE_1)                          // 000000048CF8: BF870009
	s_or_b32 exec_lo, exec_lo, s0                              // 000000048CFC: 8C7E007E
	v_dual_mov_b32 v129, 0 :: v_dual_and_b32 v6, 0x1f0, v0     // 000000048D00: CA240080 810600FF 000001F0
	s_waitcnt vmcnt(0)                                         // 000000048D0C: BF8903F7
	v_ashrrev_i32_e32 v2, 31, v1                               // 000000048D10: 3404029F
	v_cmp_gt_i32_e32 vcc_lo, 0, v1                             // 000000048D14: 7C880280
	v_cmp_le_i32_e64 s0, s21, v1                               // 000000048D18: D4430000 00020215
	v_mov_b32_e32 v132, v129                                   // 000000048D20: 7F080381
	v_mov_b32_e32 v130, v129                                   // 000000048D24: 7F040381
	v_mov_b32_e32 v131, v129                                   // 000000048D28: 7F060381
	v_lshlrev_b64 v[1:2], 10, v[1:2]                           // 000000048D2C: D73C0001 0002028A
	v_mov_b16_e64 v148.l, 0                                    // 000000048D34: D59C0094 00000080
	v_mov_b32_e32 v139, v132                                   // 000000048D3C: 7F160384
	v_dual_mov_b32 v137, v130 :: v_dual_mov_b32 v136, v129     // 000000048D40: CA100182 89880181
	v_mov_b32_e32 v138, v131                                   // 000000048D48: 7F140383
	s_or_b32 s0, vcc_lo, s0                                    // 000000048D4C: 8C00006A
	s_delay_alu instid0(SALU_CYCLE_1) | instskip(NEXT) | instid1(SALU_CYCLE_1)// 000000048D50: BF870499
	s_xor_b32 s0, s0, -1                                       // 000000048D54: 8D00C100
	s_and_saveexec_b32 s4, s0                                  // 000000048D58: BE842000
	s_cbranch_execz 14                                         // 000000048D5C: BFA5000E <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKf+0x298>
	v_add_co_u32 v7, vcc_lo, s12, v1                           // 000000048D60: D7006A07 0002020C
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_3)// 000000048D68: BF8701A1
	v_add_co_ci_u32_e64 v8, null, s13, v2, vcc_lo              // 000000048D6C: D5207C08 01AA040D
	v_mov_b16_e64 v148.l, 1                                    // 000000048D74: D59C0094 00000081
	v_add_co_u32 v7, vcc_lo, v7, v6                            // 000000048D7C: D7006A07 00020D07
	s_delay_alu instid0(VALU_DEP_1)                            // 000000048D84: BF870001
	v_add_co_ci_u32_e64 v8, null, 0, v8, vcc_lo                // 000000048D88: D5207C08 01AA1080
	global_load_b128 v[136:139], v[7:8], off                   // 000000048D90: DC5E0000 887C0007
	s_or_b32 exec_lo, exec_lo, s4                              // 000000048D98: 8C7E047E
	v_cmp_gt_u32_e32 vcc_lo, 0x200, v0                         // 000000048D9C: 7C9800FF 00000200
	v_dual_mov_b32 v142, 0 :: v_dual_mov_b32 v141, 0           // 000000048DA4: CA100080 8E8C0080
	v_mov_b32_e32 v140, 0                                      // 000000048DAC: 7F180280
	s_and_b32 s4, vcc_lo, s0                                   // 000000048DB0: 8B04006A
	s_delay_alu instid0(SALU_CYCLE_1)                          // 000000048DB4: BF870009
	s_and_saveexec_b32 s0, s4                                  // 000000048DB8: BE802004
	s_cbranch_execz 14                                         // 000000048DBC: BFA5000E <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKf+0x2f8>
	v_add_co_u32 v1, vcc_lo, s12, v1                           // 000000048DC0: D7006A01 0002020C
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_2)// 000000048DC8: BF870111
	v_add_co_ci_u32_e64 v2, null, s13, v2, vcc_lo              // 000000048DCC: D5207C02 01AA040D
	v_add_co_u32 v1, vcc_lo, v1, v6                            // 000000048DD4: D7006A01 00020D01
	s_delay_alu instid0(VALU_DEP_1)                            // 000000048DDC: BF870001
	v_add_co_ci_u32_e64 v2, null, 0, v2, vcc_lo                // 000000048DE0: D5207C02 01AA0480
	global_load_b128 v[140:143], v[1:2], off offset:512        // 000000048DE8: DC5E0200 8C7C0001
	s_waitcnt vmcnt(0)                                         // 000000048DF0: BF8903F7
	v_mov_b32_e32 v129, v143                                   // 000000048DF4: 7F02038F
	s_or_b32 exec_lo, exec_lo, s0                              // 000000048DF8: 8C7E007E
	s_branch 0                                                 // 000000048DFC: BFA00000 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKf+0x300>
	v_lshrrev_b32_e32 v1, 5, v0                                // 000000048E00: 32020085
	v_bfe_u32 v151, v0, 4, 1                                   // 000000048E04: D6100097 02050900
	s_cmp_lt_i32 s2, s20                                       // 000000048E0C: BF041402
	s_mov_b32 s14, 1                                           // 000000048E10: BE8E0081
	s_cselect_b32 s10, -1, 0                                   // 000000048E14: 980A80C1
	s_and_not1_b32 vcc_lo, exec_lo, s1                         // 000000048E18: 916A017E
	s_cbranch_vccnz 864                                        // 000000048E1C: BFA40360 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKf+0x10a0>
	v_dual_mov_b32 v169, 1.0 :: v_dual_and_b32 v2, 31, v0      // 000000048E20: CA2400F2 A902009F
	v_lshrrev_b32_e32 v7, 1, v0                                // 000000048E28: 320E0081
	s_movk_i32 s0, 0x410                                       // 000000048E2C: B0000410
	v_mul_u32_u24_e32 v9, 46, v3                               // 000000048E30: 161206AE
	s_delay_alu instid0(VALU_DEP_3)                            // 000000048E34: BF870003
	v_cmp_gt_u32_e32 vcc_lo, 16, v2                            // 000000048E38: 7C980490
	v_mad_u32_u24 v8, v3, s0, 0x6000                           // 000000048E3C: D60B0008 03FC0103 00006000
	s_waitcnt vmcnt(0)                                         // 000000048E48: BF8903F7
	v_mul_f32_e32 v170, 0x3fb8aa3b, v5                         // 000000048E4C: 11540AFF 3FB8AA3B
	v_dual_mov_b32 v128, 0 :: v_dual_and_b32 v5, 0xf8, v7      // 000000048E54: CA240080 80040EFF 000000F8
	v_mov_b32_e32 v6, 0x5040100                                // 000000048E60: 7E0C02FF 05040100
	v_lshl_add_u32 v2, v2, 5, 0xa100                           // 000000048E68: D6460002 03FD0B02 0000A100
	v_mul_u32_u24_e32 v10, 48, v149                            // 000000048E74: 16152AB0
	s_delay_alu instid0(VALU_DEP_4)                            // 000000048E78: BF870004
	v_lshlrev_b32_e32 v7, 1, v5                                // 000000048E7C: 300E0A81
	v_cmp_gt_u32_e64 s1, 16, v0                                // 000000048E80: D44C0001 00020090
	v_cndmask_b32_e32 v152, 0x1000504, v6, vcc_lo              // 000000048E88: 03300CFF 01000504
	v_lshlrev_b32_e32 v6, 1, v3                                // 000000048E90: 300C0681
	v_lshl_add_u32 v157, v1, 10, v2                            // 000000048E94: D646009D 04091501
	v_lshl_add_u32 v2, v4, 12, v2                              // 000000048E9C: D6460002 04091904
	v_mul_u32_u24_e32 v4, 24, v5                               // 000000048EA4: 16080A98
	v_add_co_u32 v154, s0, s12, v7                             // 000000048EA8: D700009A 00020E0C
	v_add_nc_u32_e32 v159, v8, v7                              // 000000048EB0: 4B3E0F08
	v_or_b32_e32 v5, 0x100, v5                                 // 000000048EB4: 380A0AFF 00000100
	s_delay_alu instid0(VALU_DEP_4)                            // 000000048EBC: BF870004
	v_lshl_or_b32 v160, v4, 1, v6                              // 000000048EC0: D65600A0 04190304
	v_add_nc_u32_e32 v4, 1, v1                                 // 000000048EC8: 4A080281
	v_bfe_u32 v7, v0, 5, 2                                     // 000000048ECC: D6100007 02090B00
	v_add_nc_u32_e32 v1, -1, v1                                // 000000048ED4: 4A0202C1
	v_add_co_ci_u32_e64 v155, null, s13, 0, s0                 // 000000048ED8: D5207C9B 0001000D
	v_cmp_lt_u32_e64 s0, 0x1ff, v0                             // 000000048EE0: D4490000 000200FF 000001FF
	v_mul_u32_u24_e32 v5, 24, v5                               // 000000048EEC: 160A0A98
	v_cmp_gt_u32_e64 s4, 0x200, v0                             // 000000048EF0: D44C0004 000200FF 00000200
	v_and_b32_e32 v1, 3, v1                                    // 000000048EFC: 36020283
	v_or_b32_e32 v162, 16, v3                                  // 000000048F00: 39440690
	v_dual_mov_b32 v3, v128 :: v_dual_and_b32 v0, 3, v4        // 000000048F04: CA240180 03000883
	v_xor_b32_e32 v4, 2, v7                                    // 000000048F0C: 3A080E82
	v_lshl_add_u32 v156, v149, 1, v8                           // 000000048F10: D646009C 04210395
	v_lshl_add_u32 v165, v1, 10, v2                            // 000000048F18: D64600A5 04091501
	v_lshl_or_b32 v166, v151, 1, 0xe100                        // 000000048F20: D65600A6 03FD0397 0000E100
	v_subrev_nc_u32_e32 v167, s11, v162                        // 000000048F2C: 4F4F440B
	v_lshl_add_u32 v164, v4, 10, v2                            // 000000048F30: D64600A4 04091504
	v_dual_mov_b32 v7, v128 :: v_dual_add_nc_u32 v168, s18, v162// 000000048F38: CA200180 07A94412
	v_mov_b32_e32 v1, v128                                     // 000000048F40: 7E020380
	v_or_b32_e32 v153, 0xe100, v6                              // 000000048F44: 39320CFF 0000E100
	v_add3_u32 v158, v6, v9, v10                               // 000000048F4C: D655009E 042A1306
	v_lshl_or_b32 v161, v5, 1, v6                              // 000000048F54: D65600A1 04190305
	v_mov_b32_e32 v4, v128                                     // 000000048F5C: 7E080380
	v_mov_b32_e32 v5, v128                                     // 000000048F60: 7E0A0380
	v_lshl_add_u32 v163, v0, 10, v2                            // 000000048F64: D64600A3 04091500
	v_mov_b32_e32 v0, 0                                        // 000000048F6C: 7E000280
	v_dual_mov_b32 v2, v128 :: v_dual_mov_b32 v143, v129       // 000000048F70: CA100180 028E0181
	v_mov_b32_e32 v6, v128                                     // 000000048F78: 7E0C0380
	v_dual_mov_b32 v8, 0 :: v_dual_mov_b32 v9, v128            // 000000048F7C: CA100080 08080180
	v_mov_b32_e32 v10, v128                                    // 000000048F84: 7E140380
	v_dual_mov_b32 v11, v128 :: v_dual_mov_b32 v80, 0          // 000000048F88: CA100180 0B500080
	v_mov_b32_e32 v12, v128                                    // 000000048F90: 7E180380
	v_dual_mov_b32 v13, v128 :: v_dual_mov_b32 v88, 0          // 000000048F94: CA100180 0D580080
	v_mov_b32_e32 v14, v128                                    // 000000048F9C: 7E1C0380
	v_dual_mov_b32 v15, v128 :: v_dual_mov_b32 v96, 0          // 000000048FA0: CA100180 0F600080
	v_dual_mov_b32 v81, v128 :: v_dual_mov_b32 v104, 0         // 000000048FA8: CA100180 51680080
	v_mov_b32_e32 v82, v128                                    // 000000048FB0: 7EA40380
	v_dual_mov_b32 v83, v128 :: v_dual_mov_b32 v112, 0         // 000000048FB4: CA100180 53700080
	v_mov_b32_e32 v84, v128                                    // 000000048FBC: 7EA80380
	v_dual_mov_b32 v85, v128 :: v_dual_mov_b32 v120, 0         // 000000048FC0: CA100180 55780080
	v_mov_b32_e32 v86, v128                                    // 000000048FC8: 7EAC0380
	v_mov_b32_e32 v87, v128                                    // 000000048FCC: 7EAE0380
	v_mov_b32_e32 v89, v128                                    // 000000048FD0: 7EB20380
	v_mov_b32_e32 v90, v128                                    // 000000048FD4: 7EB40380
	v_mov_b32_e32 v91, v128                                    // 000000048FD8: 7EB60380
	v_mov_b32_e32 v92, v128                                    // 000000048FDC: 7EB80380
	v_mov_b32_e32 v93, v128                                    // 000000048FE0: 7EBA0380
	v_mov_b32_e32 v94, v128                                    // 000000048FE4: 7EBC0380
	v_mov_b32_e32 v95, v128                                    // 000000048FE8: 7EBE0380
	v_mov_b32_e32 v97, v128                                    // 000000048FEC: 7EC20380
	v_mov_b32_e32 v98, v128                                    // 000000048FF0: 7EC40380
	v_mov_b32_e32 v99, v128                                    // 000000048FF4: 7EC60380
	v_mov_b32_e32 v100, v128                                   // 000000048FF8: 7EC80380
	v_mov_b32_e32 v101, v128                                   // 000000048FFC: 7ECA0380
	v_mov_b32_e32 v102, v128                                   // 000000049000: 7ECC0380
	v_mov_b32_e32 v103, v128                                   // 000000049004: 7ECE0380
	v_mov_b32_e32 v105, v128                                   // 000000049008: 7ED20380
	v_mov_b32_e32 v106, v128                                   // 00000004900C: 7ED40380
	v_mov_b32_e32 v107, v128                                   // 000000049010: 7ED60380
	v_mov_b32_e32 v108, v128                                   // 000000049014: 7ED80380
	v_mov_b32_e32 v109, v128                                   // 000000049018: 7EDA0380
	v_mov_b32_e32 v110, v128                                   // 00000004901C: 7EDC0380
	v_mov_b32_e32 v111, v128                                   // 000000049020: 7EDE0380
	v_mov_b32_e32 v113, v128                                   // 000000049024: 7EE20380
	v_mov_b32_e32 v114, v128                                   // 000000049028: 7EE40380
	v_mov_b32_e32 v115, v128                                   // 00000004902C: 7EE60380
	v_mov_b32_e32 v116, v128                                   // 000000049030: 7EE80380
	v_mov_b32_e32 v117, v128                                   // 000000049034: 7EEA0380
	v_mov_b32_e32 v118, v128                                   // 000000049038: 7EEC0380
	v_mov_b32_e32 v119, v128                                   // 00000004903C: 7EEE0380
	v_mov_b32_e32 v121, v128                                   // 000000049040: 7EF20380
	v_mov_b32_e32 v122, v128                                   // 000000049044: 7EF40380
	v_mov_b32_e32 v123, v128                                   // 000000049048: 7EF60380
	v_mov_b32_e32 v124, v128                                   // 00000004904C: 7EF80380
	v_mov_b32_e32 v125, v128                                   // 000000049050: 7EFA0380
	v_mov_b32_e32 v126, v128                                   // 000000049054: 7EFC0380
	v_mov_b32_e32 v127, v128                                   // 000000049058: 7EFE0380
	s_add_i32 s5, s16, 15                                      // 00000004905C: 81058F10
	s_mov_b32 s13, 0                                           // 000000049060: BE8D0080
	s_lshr_b32 s15, s5, 4                                      // 000000049064: 850F8405
	s_and_b32 s12, s5, -16                                     // 000000049068: 8B0CD005
	s_mov_b32 s17, 0x76543210                                  // 00000004906C: BE9100FF 76543210
	s_waitcnt lgkmcnt(0)                                       // 000000049074: BF89FC07
	s_barrier                                                  // 000000049078: BFBD0000
	s_waitcnt vmcnt(0)                                         // 00000004907C: BF8903F7
	ds_store_b128 v159, v[136:139]                             // 000000049080: DB7C0000 0000889F
	s_and_saveexec_b32 s5, s1                                  // 000000049088: BE852001
	ds_store_b16 v153, v148                                    // 00000004908C: D87C0000 00009499
	s_or_b32 exec_lo, exec_lo, s5                              // 000000049094: 8C7E057E
	ds_store_b16 v160, v136                                    // 000000049098: D87C0000 000088A0
	ds_store_b16_d16_hi v160, v136 offset:48                   // 0000000490A0: DA840030 000088A0
	ds_store_b16 v160, v137 offset:96                          // 0000000490A8: D87C0060 000089A0
	ds_store_b16_d16_hi v160, v137 offset:144                  // 0000000490B0: DA840090 000089A0
	ds_store_b16 v160, v138 offset:192                         // 0000000490B8: D87C00C0 00008AA0
	ds_store_b16_d16_hi v160, v138 offset:240                  // 0000000490C0: DA8400F0 00008AA0
	ds_store_b16 v160, v139 offset:288                         // 0000000490C8: D87C0120 00008BA0
	ds_store_b16_d16_hi v160, v139 offset:336                  // 0000000490D0: DA840150 00008BA0
	s_and_saveexec_b32 s5, s4                                  // 0000000490D8: BE852004
	s_cbranch_execz 18                                         // 0000000490DC: BFA50012 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKf+0x628>
	ds_store_b16 v161, v140                                    // 0000000490E0: D87C0000 00008CA1
	ds_store_b16_d16_hi v161, v140 offset:48                   // 0000000490E8: DA840030 00008CA1
	ds_store_b128 v159, v[140:143] offset:512                  // 0000000490F0: DB7C0200 00008C9F
	ds_store_b16 v160, v141 offset:12384                       // 0000000490F8: D87C3060 00008DA0
	ds_store_b16_d16_hi v160, v141 offset:12432                // 000000049100: DA843090 00008DA0
	ds_store_b16 v160, v142 offset:12480                       // 000000049108: D87C30C0 00008EA0
	ds_store_b16_d16_hi v160, v142 offset:12528                // 000000049110: DA8430F0 00008EA0
	ds_store_b16 v160, v143 offset:12576                       // 000000049118: D87C3120 00008FA0
	ds_store_b16_d16_hi v160, v143 offset:12624                // 000000049120: DA843150 00008FA0
	s_or_b32 exec_lo, exec_lo, s5                              // 000000049128: 8C7E057E
	s_cmp_ge_u32 s14, s15                                      // 00000004912C: BF090F0E
	s_waitcnt lgkmcnt(0)                                       // 000000049130: BF89FC07
	s_barrier                                                  // 000000049134: BFBD0000
	s_cbranch_scc1 79                                          // 000000049138: BFA2004F <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKf+0x778>
	v_dual_mov_b32 v132, -1 :: v_dual_add_nc_u32 v129, s13, v162// 00000004913C: CA2000C1 8481440D
	s_mov_b32 s5, exec_lo                                      // 000000049144: BE85007E
	s_delay_alu instid0(VALU_DEP_1)                            // 000000049148: BF870001
	v_cmpx_gt_u32_e64 s16, v129                                // 00000004914C: D4CC007E 00030210
	s_cbranch_execz 22                                         // 000000049154: BFA50016 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKf+0x6b0>
	s_mov_b32 s18, exec_lo                                     // 000000049158: BE92007E
	v_cmpx_le_u32_e64 s11, v129                                // 00000004915C: D4CB007E 0003020B
	s_xor_b32 s18, exec_lo, s18                                // 000000049164: 8D12127E
	s_cbranch_execz 12                                         // 000000049168: BFA5000C <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKf+0x69c>
	v_dual_mov_b32 v130, v128 :: v_dual_add_nc_u32 v129, s13, v167// 00000004916C: CA200180 82814E0D
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049174: BF870091
	v_lshlrev_b64 v[129:130], 2, v[129:130]                    // 000000049178: D73C0081 00030282
	v_add_co_u32 v129, vcc_lo, s6, v129                        // 000000049180: D7006A81 00030206
	s_delay_alu instid0(VALU_DEP_1)                            // 000000049188: BF870001
	v_add_co_ci_u32_e64 v130, null, s7, v130, vcc_lo           // 00000004918C: D5207C82 01AB0407
	global_load_b32 v132, v[129:130], off                      // 000000049194: DC520000 847C0081
	s_and_not1_saveexec_b32 s18, s18                           // 00000004919C: BE923012
	s_cbranch_execz 2                                          // 0000000491A0: BFA50002 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKf+0x6ac>
	s_waitcnt vmcnt(0)                                         // 0000000491A4: BF8903F7
	v_add_nc_u32_e32 v132, s13, v168                           // 0000000491A8: 4B09500D
	s_or_b32 exec_lo, exec_lo, s18                             // 0000000491AC: 8C7E127E
	s_delay_alu instid0(SALU_CYCLE_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 0000000491B0: BF8700A9
	s_or_b32 exec_lo, exec_lo, s5                              // 0000000491B4: 8C7E057E
	s_waitcnt vmcnt(0)                                         // 0000000491B8: BF8903F7
	v_ashrrev_i32_e32 v133, 31, v132                           // 0000000491BC: 350B089F
	v_mov_b32_e32 v131, v128                                   // 0000000491C0: 7F060380
	v_mov_b32_e32 v129, v128                                   // 0000000491C4: 7F020380
	v_mov_b32_e32 v130, v128                                   // 0000000491C8: 7F040380
	v_cmp_gt_i32_e32 vcc_lo, 0, v132                           // 0000000491CC: 7C890880
	v_cmp_le_i32_e64 s5, s21, v132                             // 0000000491D0: D4430005 00030815
	v_lshlrev_b64 v[132:133], 10, v[132:133]                   // 0000000491D8: D73C0084 0003088A
	s_delay_alu instid0(VALU_DEP_4) | instskip(SKIP_3) | instid1(SALU_CYCLE_1)// 0000000491E0: BF8704C4
	v_dual_mov_b32 v139, v131 :: v_dual_mov_b32 v138, v130     // 0000000491E4: CA100183 8B8A0182
	v_mov_b16_e64 v148.l, 0                                    // 0000000491EC: D59C0094 00000080
	v_dual_mov_b32 v137, v129 :: v_dual_mov_b32 v136, v128     // 0000000491F4: CA100181 89880180
	s_or_b32 s5, vcc_lo, s5                                    // 0000000491FC: 8C05056A
	s_xor_b32 s19, s5, -1                                      // 000000049200: 8D13C105
	s_delay_alu instid0(SALU_CYCLE_1)                          // 000000049204: BF870009
	s_and_saveexec_b32 s18, s19                                // 000000049208: BE922013
	s_cbranch_execz 9                                          // 00000004920C: BFA50009 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKf+0x734>
	v_add_co_u32 v129, vcc_lo, v154, v132                      // 000000049210: D7006A81 0003099A
	s_delay_alu instid0(VALU_DEP_1)                            // 000000049218: BF870001
	v_add_co_ci_u32_e64 v130, null, v155, v133, vcc_lo         // 00000004921C: D5207C82 01AB0B9B
	v_mov_b16_e64 v148.l, 1                                    // 000000049224: D59C0094 00000081
	global_load_b128 v[136:139], v[129:130], off               // 00000004922C: DC5E0000 887C0081
	s_or_b32 exec_lo, exec_lo, s18                             // 000000049234: 8C7E127E
	v_dual_mov_b32 v143, 0 :: v_dual_mov_b32 v142, 0           // 000000049238: CA100080 8F8E0080
	v_dual_mov_b32 v141, 0 :: v_dual_mov_b32 v140, 0           // 000000049240: CA100080 8D8C0080
	s_nor_b32 s18, s0, s5                                      // 000000049248: 8F120500
	s_delay_alu instid0(SALU_CYCLE_1)                          // 00000004924C: BF870009
	s_and_saveexec_b32 s5, s18                                 // 000000049250: BE852012
	s_cbranch_execz 7                                          // 000000049254: BFA50007 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKf+0x774>
	v_add_co_u32 v129, vcc_lo, v154, v132                      // 000000049258: D7006A81 0003099A
	s_delay_alu instid0(VALU_DEP_1)                            // 000000049260: BF870001
	v_add_co_ci_u32_e64 v130, null, v155, v133, vcc_lo         // 000000049264: D5207C82 01AB0B9B
	global_load_b128 v[140:143], v[129:130], off offset:512    // 00000004926C: DC5E0200 8C7C0081
	s_or_b32 exec_lo, exec_lo, s5                              // 000000049274: 8C7E057E
	ds_load_b128 v[171:174], v156                              // 000000049278: DBFC0000 AB00009C
	ds_load_b128 v[175:178], v156 offset:16                    // 000000049280: DBFC0010 AF00009C
	v_mov_b32_e32 v135, v128                                   // 000000049288: 7F0E0380
	v_mov_b32_e32 v129, v128                                   // 00000004928C: 7F020380
	v_mov_b32_e32 v130, v128                                   // 000000049290: 7F040380
	v_mov_b32_e32 v131, v128                                   // 000000049294: 7F060380
	v_mov_b32_e32 v132, v128                                   // 000000049298: 7F080380
	v_mov_b32_e32 v133, v128                                   // 00000004929C: 7F0A0380
	v_mov_b32_e32 v134, v128                                   // 0000000492A0: 7F0C0380
	v_mov_b32_e32 v186, v135                                   // 0000000492A4: 7F740387
	v_dual_mov_b32 v182, v131 :: v_dual_mov_b32 v181, v130     // 0000000492A8: CA100183 B6B40182
	s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_4)// 0000000492B0: BF870214
	v_dual_mov_b32 v184, v133 :: v_dual_mov_b32 v183, v132     // 0000000492B4: CA100185 B8B60184
	v_dual_mov_b32 v185, v134 :: v_dual_mov_b32 v180, v129     // 0000000492BC: CA100186 B9B40181
	v_mov_b32_e32 v179, v128                                   // 0000000492C4: 7F660380
	s_waitcnt lgkmcnt(0)                                       // 0000000492C8: BF89FC07
	s_delay_alu instid0(VALU_DEP_1)                            // 0000000492CC: BF870001
	v_wmma_f32_16x16x16_f16 v[179:186], v[171:178], v[24:31], v[179:186]// 0000000492D0: CC4040B3 1ECE31AB
	ds_load_b128 v[171:174], v156 offset:32                    // 0000000492D8: DBFC0020 AB00009C
	ds_load_b128 v[175:178], v156 offset:48                    // 0000000492E0: DBFC0030 AF00009C
	s_waitcnt lgkmcnt(0)                                       // 0000000492E8: BF89FC07
	v_wmma_f32_16x16x16_f16 v[179:186], v[171:178], v[16:23], v[179:186]// 0000000492EC: CC4040B3 1ECE21AB
	ds_load_b128 v[171:174], v156 offset:64                    // 0000000492F4: DBFC0040 AB00009C
	ds_load_b128 v[175:178], v156 offset:80                    // 0000000492FC: DBFC0050 AF00009C
	s_waitcnt lgkmcnt(0)                                       // 000000049304: BF89FC07
	v_wmma_f32_16x16x16_f16 v[179:186], v[171:178], v[40:47], v[179:186]// 000000049308: CC4040B3 1ECE51AB
	ds_load_b128 v[171:174], v156 offset:96                    // 000000049310: DBFC0060 AB00009C
	ds_load_b128 v[175:178], v156 offset:112                   // 000000049318: DBFC0070 AF00009C
	s_waitcnt lgkmcnt(0)                                       // 000000049320: BF89FC07
	v_wmma_f32_16x16x16_f16 v[179:186], v[171:178], v[32:39], v[179:186]// 000000049324: CC4040B3 1ECE41AB
	ds_load_b128 v[171:174], v156 offset:128                   // 00000004932C: DBFC0080 AB00009C
	ds_load_b128 v[175:178], v156 offset:144                   // 000000049334: DBFC0090 AF00009C
	s_waitcnt lgkmcnt(0)                                       // 00000004933C: BF89FC07
	v_wmma_f32_16x16x16_f16 v[179:186], v[171:178], v[56:63], v[179:186]// 000000049340: CC4040B3 1ECE71AB
	ds_load_b128 v[171:174], v156 offset:160                   // 000000049348: DBFC00A0 AB00009C
	ds_load_b128 v[175:178], v156 offset:176                   // 000000049350: DBFC00B0 AF00009C
	s_waitcnt lgkmcnt(0)                                       // 000000049358: BF89FC07
	v_wmma_f32_16x16x16_f16 v[179:186], v[171:178], v[48:55], v[179:186]// 00000004935C: CC4040B3 1ECE61AB
	ds_load_b128 v[171:174], v156 offset:192                   // 000000049364: DBFC00C0 AB00009C
	ds_load_b128 v[175:178], v156 offset:208                   // 00000004936C: DBFC00D0 AF00009C
	s_waitcnt lgkmcnt(0)                                       // 000000049374: BF89FC07
	v_wmma_f32_16x16x16_f16 v[179:186], v[171:178], v[72:79], v[179:186]// 000000049378: CC4040B3 1ECE91AB
	ds_load_b128 v[171:174], v156 offset:224                   // 000000049380: DBFC00E0 AB00009C
	ds_load_b128 v[175:178], v156 offset:240                   // 000000049388: DBFC00F0 AF00009C
	s_waitcnt lgkmcnt(0)                                       // 000000049390: BF89FC07
	v_wmma_f32_16x16x16_f16 v[179:186], v[171:178], v[64:71], v[179:186]// 000000049394: CC4040B3 1ECE81AB
	v_dual_mov_b32 v133, 0xff800000 :: v_dual_add_nc_u32 v172, s13, v151// 00000004939C: CA2000FF 85AD2E0D FF800000
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_3)// 0000000493A8: BF870192
	v_dual_mul_f32 v144, s22, v179 :: v_dual_mul_f32 v145, s22, v180// 0000000493AC: C8C76616 90916816
	v_dual_mul_f32 v146, s22, v181 :: v_dual_mul_f32 v147, s22, v182// 0000000493B4: C8C76A16 92936C16
	s_delay_alu instid0(VALU_DEP_3)                            // 0000000493BC: BF870003
	v_cmp_gt_u32_e32 vcc_lo, s16, v172                         // 0000000493C0: 7C995810
	v_dual_mul_f32 v129, s22, v183 :: v_dual_mul_f32 v130, s22, v184// 0000000493C4: C8C76E16 81837016
	v_dual_mul_f32 v131, s22, v185 :: v_dual_mul_f32 v132, s22, v186// 0000000493CC: C8C77216 83857416
	v_mov_b32_e32 v134, 0xff800000                             // 0000000493D4: 7F0C02FF FF800000
	s_and_b32 s18, s10, vcc_lo                                 // 0000000493DC: 8B126A0A
	ds_store_b128 v157, v[144:147]                             // 0000000493E0: DB7C0000 0000909D
	ds_store_b128 v157, v[129:132] offset:16                   // 0000000493E8: DB7C0010 0000819D
	s_waitcnt lgkmcnt(0)                                       // 0000000493F0: BF89FC07
	s_barrier                                                  // 0000000493F4: BFBD0000
	s_and_saveexec_b32 s5, s18                                 // 0000000493F8: BE852012
	s_cbranch_execz 19                                         // 0000000493FC: BFA50013 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKf+0x94c>
	ds_load_b32 v135, v163                                     // 000000049400: D8D80000 870000A3
	ds_load_b32 v171, v164                                     // 000000049408: D8D80000 AB0000A4
	ds_load_b32 v173, v165                                     // 000000049410: D8D80000 AD0000A5
	ds_load_u16_d16 v134, v166                                 // 000000049418: DA980000 860000A6
	s_waitcnt lgkmcnt(3)                                       // 000000049420: BF89FC37
	v_add_f32_e32 v135, v144, v135                             // 000000049424: 070F0F90
	s_waitcnt lgkmcnt(0)                                       // 000000049428: BF89FC07
	v_cmp_ne_u16_e64 vcc_lo, 0, v134.l                         // 00000004942C: D43D006A 00030C80
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049434: BF870092
	v_add_f32_e32 v135, v135, v171                             // 000000049438: 070F5787
	v_add_f32_e32 v135, v135, v173                             // 00000004943C: 070F5B87
	s_delay_alu instid0(VALU_DEP_1)                            // 000000049440: BF870001
	v_cndmask_b32_e32 v134, 0xff800000, v135, vcc_lo           // 000000049444: 030D0EFF FF800000
	s_or_b32 exec_lo, exec_lo, s5                              // 00000004944C: 8C7E057E
	v_add_nc_u32_e32 v135, 2, v172                             // 000000049450: 4B0F5882
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(SALU_CYCLE_1)// 000000049454: BF8704A1
	v_cmp_gt_u32_e32 vcc_lo, s16, v135                         // 000000049458: 7C990E10
	s_and_b32 s18, s10, vcc_lo                                 // 00000004945C: 8B126A0A
	s_and_saveexec_b32 s5, s18                                 // 000000049460: BE852012
	s_cbranch_execz 19                                         // 000000049464: BFA50013 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKf+0x9b4>
	ds_load_b32 v135, v163 offset:4                            // 000000049468: D8D80004 870000A3
	ds_load_b32 v144, v164 offset:4                            // 000000049470: D8D80004 900000A4
	ds_load_b32 v171, v165 offset:4                            // 000000049478: D8D80004 AB0000A5
	ds_load_u16_d16 v133, v166 offset:4                        // 000000049480: DA980004 850000A6
	s_waitcnt lgkmcnt(3)                                       // 000000049488: BF89FC37
	v_add_f32_e32 v135, v145, v135                             // 00000004948C: 070F0F91
	s_waitcnt lgkmcnt(0)                                       // 000000049490: BF89FC07
	v_cmp_ne_u16_e64 vcc_lo, 0, v133.l                         // 000000049494: D43D006A 00030A80
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004949C: BF870092
	v_add_f32_e32 v135, v135, v144                             // 0000000494A0: 070F2187
	v_add_f32_e32 v135, v135, v171                             // 0000000494A4: 070F5787
	s_delay_alu instid0(VALU_DEP_1)                            // 0000000494A8: BF870001
	v_cndmask_b32_e32 v133, 0xff800000, v135, vcc_lo           // 0000000494AC: 030B0EFF FF800000
	s_or_b32 exec_lo, exec_lo, s5                              // 0000000494B4: 8C7E057E
	v_dual_mov_b32 v144, 0xff800000 :: v_dual_add_nc_u32 v135, 4, v172// 0000000494B8: CA2000FF 90875884 FF800000
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_2) | instid1(SALU_CYCLE_1)// 0000000494C4: BF8704B1
	v_cmp_gt_u32_e32 vcc_lo, s16, v135                         // 0000000494C8: 7C990E10
	v_mov_b32_e32 v135, 0xff800000                             // 0000000494CC: 7F0E02FF FF800000
	s_and_b32 s18, s10, vcc_lo                                 // 0000000494D4: 8B126A0A
	s_and_saveexec_b32 s5, s18                                 // 0000000494D8: BE852012
	s_cbranch_execz 19                                         // 0000000494DC: BFA50013 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKf+0xa2c>
	ds_load_b32 v145, v163 offset:8                            // 0000000494E0: D8D80008 910000A3
	ds_load_b32 v171, v164 offset:8                            // 0000000494E8: D8D80008 AB0000A4
	ds_load_b32 v173, v165 offset:8                            // 0000000494F0: D8D80008 AD0000A5
	ds_load_u16_d16 v144, v166 offset:8                        // 0000000494F8: DA980008 900000A6
	s_waitcnt lgkmcnt(3)                                       // 000000049500: BF89FC37
	v_add_f32_e32 v145, v146, v145                             // 000000049504: 07232392
	s_waitcnt lgkmcnt(0)                                       // 000000049508: BF89FC07
	v_cmp_ne_u16_e64 vcc_lo, 0, v144.l                         // 00000004950C: D43D006A 00032080
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049514: BF870092
	v_add_f32_e32 v145, v145, v171                             // 000000049518: 07235791
	v_add_f32_e32 v145, v145, v173                             // 00000004951C: 07235B91
	s_delay_alu instid0(VALU_DEP_1)                            // 000000049520: BF870001
	v_cndmask_b32_e32 v144, 0xff800000, v145, vcc_lo           // 000000049524: 032122FF FF800000
	s_or_b32 exec_lo, exec_lo, s5                              // 00000004952C: 8C7E057E
	v_add_nc_u32_e32 v145, 6, v172                             // 000000049530: 4B235886
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(SALU_CYCLE_1)// 000000049534: BF8704A1
	v_cmp_gt_u32_e32 vcc_lo, s16, v145                         // 000000049538: 7C992210
	s_and_b32 s18, s10, vcc_lo                                 // 00000004953C: 8B126A0A
	s_and_saveexec_b32 s5, s18                                 // 000000049540: BE852012
	s_cbranch_execz 19                                         // 000000049544: BFA50013 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKf+0xa94>
	ds_load_b32 v145, v163 offset:12                           // 000000049548: D8D8000C 910000A3
	ds_load_b32 v146, v164 offset:12                           // 000000049550: D8D8000C 920000A4
	ds_load_b32 v171, v165 offset:12                           // 000000049558: D8D8000C AB0000A5
	ds_load_u16_d16 v135, v166 offset:12                       // 000000049560: DA98000C 870000A6
	s_waitcnt lgkmcnt(3)                                       // 000000049568: BF89FC37
	v_add_f32_e32 v145, v147, v145                             // 00000004956C: 07232393
	s_waitcnt lgkmcnt(0)                                       // 000000049570: BF89FC07
	v_cmp_ne_u16_e64 vcc_lo, 0, v135.l                         // 000000049574: D43D006A 00030E80
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004957C: BF870092
	v_add_f32_e32 v145, v145, v146                             // 000000049580: 07232591
	v_add_f32_e32 v145, v145, v171                             // 000000049584: 07235791
	s_delay_alu instid0(VALU_DEP_1)                            // 000000049588: BF870001
	v_cndmask_b32_e32 v135, 0xff800000, v145, vcc_lo           // 00000004958C: 030F22FF FF800000
	s_or_b32 exec_lo, exec_lo, s5                              // 000000049594: 8C7E057E
	v_dual_mov_b32 v146, 0xff800000 :: v_dual_add_nc_u32 v145, 8, v172// 000000049598: CA2000FF 92915888 FF800000
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_2) | instid1(SALU_CYCLE_1)// 0000000495A4: BF8704B1
	v_cmp_gt_u32_e32 vcc_lo, s16, v145                         // 0000000495A8: 7C992210
	v_mov_b32_e32 v145, 0xff800000                             // 0000000495AC: 7F2202FF FF800000
	s_and_b32 s18, s10, vcc_lo                                 // 0000000495B4: 8B126A0A
	s_and_saveexec_b32 s5, s18                                 // 0000000495B8: BE852012
	s_cbranch_execz 19                                         // 0000000495BC: BFA50013 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKf+0xb0c>
	ds_load_b32 v147, v163 offset:16                           // 0000000495C0: D8D80010 930000A3
	ds_load_b32 v171, v164 offset:16                           // 0000000495C8: D8D80010 AB0000A4
	ds_load_b32 v173, v165 offset:16                           // 0000000495D0: D8D80010 AD0000A5
	ds_load_u16_d16 v146, v166 offset:16                       // 0000000495D8: DA980010 920000A6
	s_waitcnt lgkmcnt(3)                                       // 0000000495E0: BF89FC37
	v_add_f32_e32 v129, v129, v147                             // 0000000495E4: 07032781
	s_waitcnt lgkmcnt(0)                                       // 0000000495E8: BF89FC07
	v_cmp_ne_u16_e64 vcc_lo, 0, v146.l                         // 0000000495EC: D43D006A 00032480
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000495F4: BF870092
	v_add_f32_e32 v129, v129, v171                             // 0000000495F8: 07035781
	v_add_f32_e32 v129, v129, v173                             // 0000000495FC: 07035B81
	s_delay_alu instid0(VALU_DEP_1)                            // 000000049600: BF870001
	v_cndmask_b32_e32 v146, 0xff800000, v129, vcc_lo           // 000000049604: 032502FF FF800000
	s_or_b32 exec_lo, exec_lo, s5                              // 00000004960C: 8C7E057E
	v_add_nc_u32_e32 v129, 10, v172                            // 000000049610: 4B03588A
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(SALU_CYCLE_1)// 000000049614: BF8704A1
	v_cmp_gt_u32_e32 vcc_lo, s16, v129                         // 000000049618: 7C990210
	s_and_b32 s18, s10, vcc_lo                                 // 00000004961C: 8B126A0A
	s_and_saveexec_b32 s5, s18                                 // 000000049620: BE852012
	s_cbranch_execz 19                                         // 000000049624: BFA50013 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKf+0xb74>
	ds_load_b32 v145, v163 offset:20                           // 000000049628: D8D80014 910000A3
	ds_load_b32 v147, v164 offset:20                           // 000000049630: D8D80014 930000A4
	ds_load_b32 v171, v165 offset:20                           // 000000049638: D8D80014 AB0000A5
	ds_load_u16_d16 v129, v166 offset:20                       // 000000049640: DA980014 810000A6
	s_waitcnt lgkmcnt(3)                                       // 000000049648: BF89FC37
	v_add_f32_e32 v130, v130, v145                             // 00000004964C: 07052382
	s_waitcnt lgkmcnt(0)                                       // 000000049650: BF89FC07
	v_cmp_ne_u16_e64 vcc_lo, 0, v129.l                         // 000000049654: D43D006A 00030280
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004965C: BF870092
	v_add_f32_e32 v130, v130, v147                             // 000000049660: 07052782
	v_add_f32_e32 v130, v130, v171                             // 000000049664: 07055782
	s_delay_alu instid0(VALU_DEP_1)                            // 000000049668: BF870001
	v_cndmask_b32_e32 v145, 0xff800000, v130, vcc_lo           // 00000004966C: 032304FF FF800000
	s_or_b32 exec_lo, exec_lo, s5                              // 000000049674: 8C7E057E
	v_add_nc_u32_e32 v129, 12, v172                            // 000000049678: 4B03588C
	v_mov_b32_e32 v147, 0xff800000                             // 00000004967C: 7F2602FF FF800000
	v_mov_b32_e32 v171, 0xff800000                             // 000000049684: 7F5602FF FF800000
	s_delay_alu instid0(VALU_DEP_3) | instskip(SKIP_1) | instid1(SALU_CYCLE_1)// 00000004968C: BF8704A3
	v_cmp_gt_u32_e32 vcc_lo, s16, v129                         // 000000049690: 7C990210
	s_and_b32 s18, s10, vcc_lo                                 // 000000049694: 8B126A0A
	s_and_saveexec_b32 s5, s18                                 // 000000049698: BE852012
	s_cbranch_execz 19                                         // 00000004969C: BFA50013 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKf+0xbec>
	ds_load_b32 v130, v163 offset:24                           // 0000000496A0: D8D80018 820000A3
	ds_load_b32 v171, v164 offset:24                           // 0000000496A8: D8D80018 AB0000A4
	ds_load_b32 v173, v165 offset:24                           // 0000000496B0: D8D80018 AD0000A5
	ds_load_u16_d16 v129, v166 offset:24                       // 0000000496B8: DA980018 810000A6
	s_waitcnt lgkmcnt(3)                                       // 0000000496C0: BF89FC37
	v_add_f32_e32 v130, v131, v130                             // 0000000496C4: 07050583
	s_waitcnt lgkmcnt(0)                                       // 0000000496C8: BF89FC07
	v_cmp_ne_u16_e64 vcc_lo, 0, v129.l                         // 0000000496CC: D43D006A 00030280
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000496D4: BF870092
	v_add_f32_e32 v130, v130, v171                             // 0000000496D8: 07055782
	v_add_f32_e32 v130, v130, v173                             // 0000000496DC: 07055B82
	s_delay_alu instid0(VALU_DEP_1)                            // 0000000496E0: BF870001
	v_cndmask_b32_e32 v171, 0xff800000, v130, vcc_lo           // 0000000496E4: 035704FF FF800000
	s_or_b32 exec_lo, exec_lo, s5                              // 0000000496EC: 8C7E057E
	v_add_nc_u32_e32 v129, 14, v172                            // 0000000496F0: 4B03588E
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(SALU_CYCLE_1)// 0000000496F4: BF8704A1
	v_cmp_gt_u32_e32 vcc_lo, s16, v129                         // 0000000496F8: 7C990210
	s_and_b32 s18, s10, vcc_lo                                 // 0000000496FC: 8B126A0A
	s_and_saveexec_b32 s5, s18                                 // 000000049700: BE852012
	s_cbranch_execz 19                                         // 000000049704: BFA50013 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKf+0xc54>
	ds_load_b32 v130, v163 offset:28                           // 000000049708: D8D8001C 820000A3
	ds_load_b32 v131, v164 offset:28                           // 000000049710: D8D8001C 830000A4
	ds_load_b32 v147, v165 offset:28                           // 000000049718: D8D8001C 930000A5
	ds_load_u16_d16 v129, v166 offset:28                       // 000000049720: DA98001C 810000A6
	s_waitcnt lgkmcnt(3)                                       // 000000049728: BF89FC37
	v_add_f32_e32 v130, v132, v130                             // 00000004972C: 07050584
	s_waitcnt lgkmcnt(0)                                       // 000000049730: BF89FC07
	v_cmp_ne_u16_e64 vcc_lo, 0, v129.l                         // 000000049734: D43D006A 00030280
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 00000004973C: BF870092
	v_add_f32_e32 v130, v130, v131                             // 000000049740: 07050782
	v_add_f32_e32 v130, v130, v147                             // 000000049744: 07052782
	s_delay_alu instid0(VALU_DEP_1)                            // 000000049748: BF870001
	v_cndmask_b32_e32 v147, 0xff800000, v130, vcc_lo           // 00000004974C: 032704FF FF800000
	s_or_b32 exec_lo, exec_lo, s5                              // 000000049754: 8C7E057E
	v_max3_f32 v129, v134, 0xff800000, v133                    // 000000049758: D61C0081 0615FF86 FF800000
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049764: BF870091
	v_max3_f32 v129, v129, v144, v135                          // 000000049768: D61C0081 061F2181
	v_max3_f32 v129, v129, v146, v145                          // 000000049770: D61C0081 06472581
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049778: BF870091
	v_max3_f32 v129, v129, v171, v147                          // 00000004977C: D61C0081 064F5781
	v_mov_b32_e32 v130, v129                                   // 000000049784: 7F040381
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049788: BF870091
	v_permlanex16_b32 v130, v130, s17, 0xfedcba98              // 00000004978C: D65C0082 03FC2382 FEDCBA98
	v_max3_f32 v129, v170, v129, v130                          // 000000049798: D61C0081 060B03AA
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 0000000497A0: BF8700A1
	v_cmp_neq_f32_e32 vcc_lo, 0xff800000, v129                 // 0000000497A4: 7C3B02FF FF800000
	v_cndmask_b32_e32 v131, 0, v129, vcc_lo                    // 0000000497AC: 03070280
	v_sub_f32_e32 v130, v170, v131                             // 0000000497B0: 090507AA
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(TRANS32_DEP_1)// 0000000497B4: BF870291
	v_exp_f32_e32 v130, v130                                   // 0000000497B8: 7F044B82
	v_cmp_neq_f32_e32 vcc_lo, 1.0, v130                        // 0000000497BC: 7C3B04F2
	s_cbranch_vccz 64                                          // 0000000497C0: BFA30040 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKf+0xdc4>
	v_mul_f32_e32 v120, v130, v120                             // 0000000497C4: 10F0F182
	v_mul_f32_e32 v121, v130, v121                             // 0000000497C8: 10F2F382
	v_mul_f32_e32 v122, v130, v122                             // 0000000497CC: 10F4F582
	v_mul_f32_e32 v123, v130, v123                             // 0000000497D0: 10F6F782
	v_mul_f32_e32 v124, v130, v124                             // 0000000497D4: 10F8F982
	v_mul_f32_e32 v125, v130, v125                             // 0000000497D8: 10FAFB82
	v_mul_f32_e32 v126, v130, v126                             // 0000000497DC: 10FCFD82
	v_mul_f32_e32 v127, v130, v127                             // 0000000497E0: 10FEFF82
	v_mul_f32_e32 v112, v130, v112                             // 0000000497E4: 10E0E182
	v_mul_f32_e32 v113, v130, v113                             // 0000000497E8: 10E2E382
	v_mul_f32_e32 v114, v130, v114                             // 0000000497EC: 10E4E582
	v_mul_f32_e32 v115, v130, v115                             // 0000000497F0: 10E6E782
	v_mul_f32_e32 v116, v130, v116                             // 0000000497F4: 10E8E982
	v_mul_f32_e32 v117, v130, v117                             // 0000000497F8: 10EAEB82
	v_mul_f32_e32 v118, v130, v118                             // 0000000497FC: 10ECED82
	v_mul_f32_e32 v119, v130, v119                             // 000000049800: 10EEEF82
	v_mul_f32_e32 v104, v130, v104                             // 000000049804: 10D0D182
	v_mul_f32_e32 v105, v130, v105                             // 000000049808: 10D2D382
	v_mul_f32_e32 v106, v130, v106                             // 00000004980C: 10D4D582
	v_mul_f32_e32 v107, v130, v107                             // 000000049810: 10D6D782
	v_mul_f32_e32 v108, v130, v108                             // 000000049814: 10D8D982
	v_mul_f32_e32 v109, v130, v109                             // 000000049818: 10DADB82
	v_mul_f32_e32 v110, v130, v110                             // 00000004981C: 10DCDD82
	v_mul_f32_e32 v111, v130, v111                             // 000000049820: 10DEDF82
	v_mul_f32_e32 v96, v130, v96                               // 000000049824: 10C0C182
	v_mul_f32_e32 v97, v130, v97                               // 000000049828: 10C2C382
	v_mul_f32_e32 v98, v130, v98                               // 00000004982C: 10C4C582
	v_mul_f32_e32 v99, v130, v99                               // 000000049830: 10C6C782
	v_mul_f32_e32 v100, v130, v100                             // 000000049834: 10C8C982
	v_mul_f32_e32 v101, v130, v101                             // 000000049838: 10CACB82
	v_mul_f32_e32 v102, v130, v102                             // 00000004983C: 10CCCD82
	v_mul_f32_e32 v103, v130, v103                             // 000000049840: 10CECF82
	v_mul_f32_e32 v88, v130, v88                               // 000000049844: 10B0B182
	v_mul_f32_e32 v89, v130, v89                               // 000000049848: 10B2B382
	v_mul_f32_e32 v90, v130, v90                               // 00000004984C: 10B4B582
	v_mul_f32_e32 v91, v130, v91                               // 000000049850: 10B6B782
	v_mul_f32_e32 v92, v130, v92                               // 000000049854: 10B8B982
	v_mul_f32_e32 v93, v130, v93                               // 000000049858: 10BABB82
	v_mul_f32_e32 v94, v130, v94                               // 00000004985C: 10BCBD82
	v_mul_f32_e32 v95, v130, v95                               // 000000049860: 10BEBF82
	v_mul_f32_e32 v80, v130, v80                               // 000000049864: 10A0A182
	v_mul_f32_e32 v81, v130, v81                               // 000000049868: 10A2A382
	v_mul_f32_e32 v82, v130, v82                               // 00000004986C: 10A4A582
	v_mul_f32_e32 v83, v130, v83                               // 000000049870: 10A6A782
	v_mul_f32_e32 v84, v130, v84                               // 000000049874: 10A8A982
	v_mul_f32_e32 v85, v130, v85                               // 000000049878: 10AAAB82
	v_mul_f32_e32 v86, v130, v86                               // 00000004987C: 10ACAD82
	v_mul_f32_e32 v87, v130, v87                               // 000000049880: 10AEAF82
	v_mul_f32_e32 v8, v130, v8                                 // 000000049884: 10101182
	v_mul_f32_e32 v9, v130, v9                                 // 000000049888: 10121382
	v_mul_f32_e32 v10, v130, v10                               // 00000004988C: 10141582
	v_mul_f32_e32 v11, v130, v11                               // 000000049890: 10161782
	v_mul_f32_e32 v12, v130, v12                               // 000000049894: 10181982
	v_mul_f32_e32 v13, v130, v13                               // 000000049898: 101A1B82
	v_mul_f32_e32 v14, v130, v14                               // 00000004989C: 101C1D82
	v_mul_f32_e32 v15, v130, v15                               // 0000000498A0: 101E1F82
	v_mul_f32_e32 v0, v130, v0                                 // 0000000498A4: 10000182
	v_mul_f32_e32 v1, v130, v1                                 // 0000000498A8: 10020382
	v_mul_f32_e32 v2, v130, v2                                 // 0000000498AC: 10040582
	v_mul_f32_e32 v3, v130, v3                                 // 0000000498B0: 10060782
	v_mul_f32_e32 v4, v130, v4                                 // 0000000498B4: 10080982
	v_mul_f32_e32 v5, v130, v5                                 // 0000000498B8: 100A0B82
	v_mul_f32_e32 v6, v130, v6                                 // 0000000498BC: 100C0D82
	v_mul_f32_e32 v7, v130, v7                                 // 0000000498C0: 100E0F82
	v_sub_f32_e32 v132, v134, v131                             // 0000000498C4: 09090786
	v_mov_b16_e64 v134.h, 0 op_sel:[0,1]                       // 0000000498C8: D59C4086 00000080
	v_sub_f32_e32 v144, v144, v131                             // 0000000498D0: 09210790
	v_sub_f32_e32 v146, v146, v131                             // 0000000498D4: 09250792
	ds_load_b128 v[180:183], v158                              // 0000000498D8: DBFC0000 B400009E
	ds_load_b128 v[184:187], v158 offset:16                    // 0000000498E0: DBFC0010 B800009E
	v_exp_f32_e32 v132, v132                                   // 0000000498E8: 7F084B84
	v_sub_f32_e32 v135, v135, v131                             // 0000000498EC: 090F0787
	v_exp_f32_e32 v144, v144                                   // 0000000498F0: 7F204B90
	v_exp_f32_e32 v146, v146                                   // 0000000498F4: 7F244B92
	v_sub_f32_e32 v145, v145, v131                             // 0000000498F8: 09230791
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000498FC: BF870092
	v_exp_f32_e32 v135, v135                                   // 000000049900: 7F0E4B87
	v_exp_f32_e32 v145, v145                                   // 000000049904: 7F224B91
	v_cvt_f16_f32_e64 v134.l, v132                             // 000000049908: D58A0086 00000184
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049910: BF870091
	v_dual_sub_f32 v133, v133, v131 :: v_dual_mov_b32 v170, v134// 000000049914: C9510785 85AA0186
	v_exp_f32_e32 v133, v133                                   // 00000004991C: 7F0A4B85
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049920: BF870091
	v_permlanex16_b32 v170, v170, s17, 0xfedcba98              // 000000049924: D65C00AA 03FC23AA FEDCBA98
	v_perm_b32 v172, v170, v134, v152                          // 000000049930: D64400AC 06630DAA
	s_delay_alu instid0(TRANS32_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049938: BF870095
	v_cvt_f16_f32_e64 v134.l, v133                             // 00000004993C: D58A0086 00000185
	v_mov_b32_e32 v170, v134                                   // 000000049944: 7F540386
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049948: BF870091
	v_permlanex16_b32 v170, v170, s17, 0xfedcba98              // 00000004994C: D65C00AA 03FC23AA FEDCBA98
	v_perm_b32 v173, v170, v134, v152                          // 000000049958: D64400AD 06630DAA
	v_cvt_f16_f32_e64 v134.l, v144                             // 000000049960: D58A0086 00000190
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049968: BF870091
	v_mov_b32_e32 v170, v134                                   // 00000004996C: 7F540386
	v_permlanex16_b32 v170, v170, s17, 0xfedcba98              // 000000049970: D65C00AA 03FC23AA FEDCBA98
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_1)// 00000004997C: BF8700A1
	v_perm_b32 v174, v170, v134, v152                          // 000000049980: D64400AE 06630DAA
	v_cvt_f16_f32_e64 v134.l, v135                             // 000000049988: D58A0086 00000187
	v_mov_b32_e32 v170, v134                                   // 000000049990: 7F540386
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049994: BF870091
	v_permlanex16_b32 v170, v170, s17, 0xfedcba98              // 000000049998: D65C00AA 03FC23AA FEDCBA98
	v_perm_b32 v175, v170, v134, v152                          // 0000000499A4: D64400AF 06630DAA
	v_cvt_f16_f32_e64 v134.l, v146                             // 0000000499AC: D58A0086 00000192
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000499B4: BF870091
	v_mov_b32_e32 v170, v134                                   // 0000000499B8: 7F540386
	v_permlanex16_b32 v170, v170, s17, 0xfedcba98              // 0000000499BC: D65C00AA 03FC23AA FEDCBA98
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_3) | instid1(VALU_DEP_3)// 0000000499C8: BF8701C1
	v_perm_b32 v176, v170, v134, v152                          // 0000000499CC: D64400B0 06630DAA
	v_cvt_f16_f32_e64 v134.l, v145                             // 0000000499D4: D58A0086 00000191
	v_sub_f32_e32 v170, v171, v131                             // 0000000499DC: 095507AB
	v_sub_f32_e32 v131, v147, v131                             // 0000000499E0: 09070793
	v_mov_b32_e32 v171, v134                                   // 0000000499E4: 7F560386
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_2)// 0000000499E8: BF870113
	v_exp_f32_e32 v170, v170                                   // 0000000499EC: 7F544BAA
	v_exp_f32_e32 v131, v131                                   // 0000000499F0: 7F064B83
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 0000000499F4: BF870091
	v_permlanex16_b32 v171, v171, s17, 0xfedcba98              // 0000000499F8: D65C00AB 03FC23AB FEDCBA98
	v_perm_b32 v177, v171, v134, v152                          // 000000049A04: D64400B1 06630DAB
	s_delay_alu instid0(TRANS32_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049A0C: BF870096
	v_cvt_f16_f32_e64 v134.l, v170                             // 000000049A10: D58A0086 000001AA
	v_mov_b32_e32 v147, v134                                   // 000000049A18: 7F260386
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049A1C: BF870091
	v_permlanex16_b32 v147, v147, s17, 0xfedcba98              // 000000049A20: D65C0093 03FC2393 FEDCBA98
	v_perm_b32 v178, v147, v134, v152                          // 000000049A2C: D64400B2 06630D93
	s_delay_alu instid0(TRANS32_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049A34: BF870095
	v_cvt_f16_f32_e64 v134.l, v131                             // 000000049A38: D58A0086 00000183
	v_mov_b32_e32 v147, v134                                   // 000000049A40: 7F260386
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049A44: BF870091
	v_permlanex16_b32 v147, v147, s17, 0xfedcba98              // 000000049A48: D65C0093 03FC2393 FEDCBA98
	v_perm_b32 v179, v147, v134, v152                          // 000000049A54: D64400B3 06630D93
	s_waitcnt lgkmcnt(0)                                       // 000000049A5C: BF89FC07
	s_delay_alu instid0(VALU_DEP_1)                            // 000000049A60: BF870001
	v_wmma_f32_16x16x16_f16 v[120:127], v[180:187], v[172:179], v[120:127]// 000000049A64: CC404078 1DE359B4
	ds_load_b128 v[180:183], v158 offset:768                   // 000000049A6C: DBFC0300 B400009E
	ds_load_b128 v[184:187], v158 offset:784                   // 000000049A74: DBFC0310 B800009E
	s_waitcnt lgkmcnt(0)                                       // 000000049A7C: BF89FC07
	v_wmma_f32_16x16x16_f16 v[112:119], v[180:187], v[172:179], v[112:119]// 000000049A80: CC404070 1DC359B4
	ds_load_b128 v[180:183], v158 offset:1536                  // 000000049A88: DBFC0600 B400009E
	ds_load_b128 v[184:187], v158 offset:1552                  // 000000049A90: DBFC0610 B800009E
	s_waitcnt lgkmcnt(0)                                       // 000000049A98: BF89FC07
	v_wmma_f32_16x16x16_f16 v[104:111], v[180:187], v[172:179], v[104:111]// 000000049A9C: CC404068 1DA359B4
	ds_load_b128 v[180:183], v158 offset:2304                  // 000000049AA4: DBFC0900 B400009E
	ds_load_b128 v[184:187], v158 offset:2320                  // 000000049AAC: DBFC0910 B800009E
	s_waitcnt lgkmcnt(0)                                       // 000000049AB4: BF89FC07
	v_wmma_f32_16x16x16_f16 v[96:103], v[180:187], v[172:179], v[96:103]// 000000049AB8: CC404060 1D8359B4
	ds_load_b128 v[180:183], v158 offset:3072                  // 000000049AC0: DBFC0C00 B400009E
	ds_load_b128 v[184:187], v158 offset:3088                  // 000000049AC8: DBFC0C10 B800009E
	s_waitcnt lgkmcnt(0)                                       // 000000049AD0: BF89FC07
	v_wmma_f32_16x16x16_f16 v[88:95], v[180:187], v[172:179], v[88:95]// 000000049AD4: CC404058 1D6359B4
	ds_load_b128 v[180:183], v158 offset:3840                  // 000000049ADC: DBFC0F00 B400009E
	ds_load_b128 v[184:187], v158 offset:3856                  // 000000049AE4: DBFC0F10 B800009E
	s_waitcnt lgkmcnt(0)                                       // 000000049AEC: BF89FC07
	v_wmma_f32_16x16x16_f16 v[80:87], v[180:187], v[172:179], v[80:87]// 000000049AF0: CC404050 1D4359B4
	ds_load_b128 v[180:183], v158 offset:4608                  // 000000049AF8: DBFC1200 B400009E
	ds_load_b128 v[184:187], v158 offset:4624                  // 000000049B00: DBFC1210 B800009E
	s_waitcnt lgkmcnt(0)                                       // 000000049B08: BF89FC07
	v_wmma_f32_16x16x16_f16 v[8:15], v[180:187], v[172:179], v[8:15]// 000000049B0C: CC404008 1C2359B4
	ds_load_b128 v[180:183], v158 offset:5376                  // 000000049B14: DBFC1500 B400009E
	ds_load_b128 v[184:187], v158 offset:5392                  // 000000049B1C: DBFC1510 B800009E
	s_waitcnt lgkmcnt(0)                                       // 000000049B24: BF89FC07
	v_wmma_f32_16x16x16_f16 v[0:7], v[180:187], v[172:179], v[0:7]// 000000049B28: CC404000 1C0359B4
	v_add_f32_e32 v132, 0, v132                                // 000000049B30: 07090880
	s_add_i32 s13, s13, 16                                     // 000000049B34: 810D900D
	s_add_i32 s14, s14, 1                                      // 000000049B38: 810E810E
	s_cmp_eq_u32 s12, s13                                      // 000000049B3C: BF060D0C
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049B40: BF870091
	v_add_f32_e32 v132, v132, v133                             // 000000049B44: 07090B84
	v_add_f32_e32 v132, v132, v144                             // 000000049B48: 07092184
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049B4C: BF870091
	v_add_f32_e32 v132, v132, v135                             // 000000049B50: 07090F84
	v_add_f32_e32 v132, v132, v146                             // 000000049B54: 07092584
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049B58: BF870091
	v_add_f32_e32 v132, v132, v145                             // 000000049B5C: 07092384
	v_add_f32_e32 v132, v132, v170                             // 000000049B60: 07095584
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049B64: BF870091
	v_add_f32_e32 v131, v132, v131                             // 000000049B68: 07070784
	v_mov_b32_e32 v132, v131                                   // 000000049B6C: 7F080383
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049B70: BF870091
	v_permlanex16_b32 v132, v132, s17, 0xfedcba98              // 000000049B74: D65C0084 03FC2384 FEDCBA98
	v_add_f32_e32 v131, v131, v132                             // 000000049B80: 07070983
	s_delay_alu instid0(VALU_DEP_1)                            // 000000049B84: BF870001
	v_fmac_f32_e32 v131, v169, v130                            // 000000049B88: 570705A9
	s_cbranch_scc1 71                                          // 000000049B8C: BFA20047 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKf+0x11ac>
	s_delay_alu instid0(VALU_DEP_1)                            // 000000049B90: BF870001
	v_dual_mov_b32 v170, v129 :: v_dual_mov_b32 v169, v131     // 000000049B94: CA100181 AAA80183
	s_branch 64821                                             // 000000049B9C: BFA0FD35 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKf+0x574>
	v_mov_b32_e32 v127, 0                                      // 000000049BA0: 7EFE0280
	s_delay_alu instid0(VALU_DEP_1)                            // 000000049BA4: BF870001
	v_dual_mov_b32 v131, 1.0 :: v_dual_mov_b32 v126, v127      // 000000049BA8: CA1000F2 837E017F
	v_mov_b32_e32 v125, v127                                   // 000000049BB0: 7EFA037F
	v_mov_b32_e32 v124, v127                                   // 000000049BB4: 7EF8037F
	v_mov_b32_e32 v123, v127                                   // 000000049BB8: 7EF6037F
	v_mov_b32_e32 v122, v127                                   // 000000049BBC: 7EF4037F
	v_mov_b32_e32 v121, v127                                   // 000000049BC0: 7EF2037F
	v_mov_b32_e32 v120, v127                                   // 000000049BC4: 7EF0037F
	v_mov_b32_e32 v119, v127                                   // 000000049BC8: 7EEE037F
	v_mov_b32_e32 v118, v127                                   // 000000049BCC: 7EEC037F
	v_mov_b32_e32 v117, v127                                   // 000000049BD0: 7EEA037F
	v_mov_b32_e32 v116, v127                                   // 000000049BD4: 7EE8037F
	v_mov_b32_e32 v115, v127                                   // 000000049BD8: 7EE6037F
	v_mov_b32_e32 v114, v127                                   // 000000049BDC: 7EE4037F
	v_mov_b32_e32 v113, v127                                   // 000000049BE0: 7EE2037F
	v_mov_b32_e32 v112, v127                                   // 000000049BE4: 7EE0037F
	v_mov_b32_e32 v111, v127                                   // 000000049BE8: 7EDE037F
	v_mov_b32_e32 v110, v127                                   // 000000049BEC: 7EDC037F
	v_mov_b32_e32 v109, v127                                   // 000000049BF0: 7EDA037F
	v_mov_b32_e32 v108, v127                                   // 000000049BF4: 7ED8037F
	v_mov_b32_e32 v107, v127                                   // 000000049BF8: 7ED6037F
	v_mov_b32_e32 v106, v127                                   // 000000049BFC: 7ED4037F
	v_mov_b32_e32 v105, v127                                   // 000000049C00: 7ED2037F
	v_mov_b32_e32 v104, v127                                   // 000000049C04: 7ED0037F
	v_mov_b32_e32 v103, v127                                   // 000000049C08: 7ECE037F
	v_mov_b32_e32 v102, v127                                   // 000000049C0C: 7ECC037F
	v_mov_b32_e32 v101, v127                                   // 000000049C10: 7ECA037F
	v_mov_b32_e32 v100, v127                                   // 000000049C14: 7EC8037F
	v_mov_b32_e32 v99, v127                                    // 000000049C18: 7EC6037F
	v_mov_b32_e32 v98, v127                                    // 000000049C1C: 7EC4037F
	v_mov_b32_e32 v97, v127                                    // 000000049C20: 7EC2037F
	v_mov_b32_e32 v96, v127                                    // 000000049C24: 7EC0037F
	v_mov_b32_e32 v95, v127                                    // 000000049C28: 7EBE037F
	v_mov_b32_e32 v94, v127                                    // 000000049C2C: 7EBC037F
	v_mov_b32_e32 v93, v127                                    // 000000049C30: 7EBA037F
	v_mov_b32_e32 v92, v127                                    // 000000049C34: 7EB8037F
	v_mov_b32_e32 v91, v127                                    // 000000049C38: 7EB6037F
	v_mov_b32_e32 v90, v127                                    // 000000049C3C: 7EB4037F
	v_mov_b32_e32 v89, v127                                    // 000000049C40: 7EB2037F
	v_mov_b32_e32 v88, v127                                    // 000000049C44: 7EB0037F
	v_mov_b32_e32 v87, v127                                    // 000000049C48: 7EAE037F
	v_mov_b32_e32 v86, v127                                    // 000000049C4C: 7EAC037F
	v_mov_b32_e32 v85, v127                                    // 000000049C50: 7EAA037F
	v_mov_b32_e32 v84, v127                                    // 000000049C54: 7EA8037F
	v_mov_b32_e32 v83, v127                                    // 000000049C58: 7EA6037F
	v_mov_b32_e32 v82, v127                                    // 000000049C5C: 7EA4037F
	v_mov_b32_e32 v81, v127                                    // 000000049C60: 7EA2037F
	v_mov_b32_e32 v80, v127                                    // 000000049C64: 7EA0037F
	v_mov_b32_e32 v15, v127                                    // 000000049C68: 7E1E037F
	v_mov_b32_e32 v14, v127                                    // 000000049C6C: 7E1C037F
	v_mov_b32_e32 v13, v127                                    // 000000049C70: 7E1A037F
	v_mov_b32_e32 v12, v127                                    // 000000049C74: 7E18037F
	v_mov_b32_e32 v11, v127                                    // 000000049C78: 7E16037F
	v_mov_b32_e32 v10, v127                                    // 000000049C7C: 7E14037F
	v_mov_b32_e32 v9, v127                                     // 000000049C80: 7E12037F
	v_mov_b32_e32 v8, v127                                     // 000000049C84: 7E10037F
	v_mov_b32_e32 v7, v127                                     // 000000049C88: 7E0E037F
	v_mov_b32_e32 v6, v127                                     // 000000049C8C: 7E0C037F
	s_waitcnt vmcnt(0)                                         // 000000049C90: BF8903F7
	v_mov_b32_e32 v5, v127                                     // 000000049C94: 7E0A037F
	v_mov_b32_e32 v4, v127                                     // 000000049C98: 7E08037F
	v_mov_b32_e32 v3, v127                                     // 000000049C9C: 7E06037F
	v_mov_b32_e32 v2, v127                                     // 000000049CA0: 7E04037F
	v_mov_b32_e32 v1, v127                                     // 000000049CA4: 7E02037F
	v_mov_b32_e32 v0, v127                                     // 000000049CA8: 7E00037F
	s_and_b32 vcc_lo, exec_lo, s10                             // 000000049CAC: 8B6A0A7E
	s_cbranch_vccz 246                                         // 000000049CB0: BFA300F6 <_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKf+0x158c>
	s_delay_alu instid0(VALU_DEP_1)                            // 000000049CB4: BF870001
	v_div_scale_f32 v16, null, v131, v131, 1.0                 // 000000049CB8: D6FC7C10 03CB0783
	v_div_scale_f32 v19, vcc_lo, 1.0, v131, 1.0                // 000000049CC0: D6FC6A13 03CB06F2
	s_lshl_b64 s[0:1], s[2:3], 17                              // 000000049CC8: 84809102
	v_rcp_f32_e32 v17, v16                                     // 000000049CCC: 7E225510
	s_add_u32 s0, s8, s0                                       // 000000049CD0: 80000008
	v_lshlrev_b32_e32 v21, 2, v149                             // 000000049CD4: 302B2A82
	s_addc_u32 s1, s9, s1                                      // 000000049CD8: 82010109
	s_delay_alu instid0(TRANS32_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049CDC: BF870095
	v_fma_f32 v18, -v16, v17, 1.0                              // 000000049CE0: D6130012 23CA2310
	v_fmac_f32_e32 v17, v18, v17                               // 000000049CE8: 56222312
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049CEC: BF870091
	v_mul_f32_e32 v18, v19, v17                                // 000000049CF0: 10242313
	v_fma_f32 v20, -v16, v18, v19                              // 000000049CF4: D6130014 244E2510
	s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(VALU_DEP_2)// 000000049CFC: BF870121
	v_fmac_f32_e32 v18, v20, v17                               // 000000049D00: 56242314
	v_lshlrev_b32_e32 v20, 11, v150                            // 000000049D04: 30292C8B
	v_fma_f32 v16, -v16, v18, v19                              // 000000049D08: D6130010 244E2510
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_3)// 000000049D10: BF870191
	v_div_fmas_f32 v16, v16, v17, v18                          // 000000049D14: D6370010 044A2310
	v_add_co_u32 v17, s0, s0, v20                              // 000000049D1C: D7000011 00022800
	s_delay_alu instid0(VALU_DEP_1) | instskip(NEXT) | instid1(VALU_DEP_3)// 000000049D24: BF870191
	v_add_co_ci_u32_e64 v18, null, s1, 0, s0                   // 000000049D28: D5207C12 00010001
	v_div_fixup_f32 v16, v16, v131, 1.0                        // 000000049D30: D6270010 03CB0710
	s_delay_alu instid0(VALU_DEP_3) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049D38: BF870093
	v_add_co_u32 v17, vcc_lo, v17, v21                         // 000000049D3C: D7006A11 00022B11
	v_add_co_ci_u32_e64 v18, null, 0, v18, vcc_lo              // 000000049D44: D5207C12 01AA2480
	v_cmp_lt_f32_e32 vcc_lo, 0, v131                           // 000000049D4C: 7C230680
	s_delay_alu instid0(VALU_DEP_4) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049D50: BF870094
	v_dual_cndmask_b32 v19, 0, v16 :: v_dual_lshlrev_b32 v22, 2, v151// 000000049D54: CA622080 13172E82
	v_mul_f32_e32 v23, v19, v124                               // 000000049D5C: 102EF913
	s_delay_alu instid0(VALU_DEP_2) | instskip(NEXT) | instid1(VALU_DEP_1)// 000000049D60: BF870092
	v_add_co_u32 v16, vcc_lo, v17, v22                         // 000000049D64: D7006A10 00022D11
	v_add_co_ci_u32_e64 v17, null, 0, v18, vcc_lo              // 000000049D6C: D5207C11 01AA2480
	v_mul_f32_e32 v18, v19, v120                               // 000000049D74: 1024F113
	v_mul_f32_e32 v20, v19, v121                               // 000000049D78: 1028F313
	v_mul_f32_e32 v21, v19, v122                               // 000000049D7C: 102AF513
	v_mul_f32_e32 v22, v19, v123                               // 000000049D80: 102CF713
	v_mul_f32_e32 v24, v19, v125                               // 000000049D84: 1030FB13
	v_mul_f32_e32 v25, v19, v126                               // 000000049D88: 1032FD13
	v_mul_f32_e32 v26, v19, v127                               // 000000049D8C: 1034FF13
	v_mul_f32_e32 v27, v19, v112                               // 000000049D90: 1036E113
	v_mul_f32_e32 v28, v19, v113                               // 000000049D94: 1038E313
	v_mul_f32_e32 v29, v19, v114                               // 000000049D98: 103AE513
	v_mul_f32_e32 v30, v19, v115                               // 000000049D9C: 103CE713
	v_mul_f32_e32 v31, v19, v116                               // 000000049DA0: 103EE913
	v_mul_f32_e32 v32, v19, v117                               // 000000049DA4: 1040EB13
	v_mul_f32_e32 v33, v19, v118                               // 000000049DA8: 1042ED13
	v_mul_f32_e32 v34, v19, v119                               // 000000049DAC: 1044EF13
	s_clause 0xf                                               // 000000049DB0: BF85000F
	global_store_b32 v[16:17], v18, off                        // 000000049DB4: DC6A0000 007C1210
	global_store_b32 v[16:17], v20, off offset:8               // 000000049DBC: DC6A0008 007C1410
	global_store_b32 v[16:17], v21, off offset:16              // 000000049DC4: DC6A0010 007C1510
	global_store_b32 v[16:17], v22, off offset:24              // 000000049DCC: DC6A0018 007C1610
	global_store_b32 v[16:17], v23, off offset:32              // 000000049DD4: DC6A0020 007C1710
	global_store_b32 v[16:17], v24, off offset:40              // 000000049DDC: DC6A0028 007C1810
	global_store_b32 v[16:17], v25, off offset:48              // 000000049DE4: DC6A0030 007C1910
	global_store_b32 v[16:17], v26, off offset:56              // 000000049DEC: DC6A0038 007C1A10
	global_store_b32 v[16:17], v27, off offset:64              // 000000049DF4: DC6A0040 007C1B10
	global_store_b32 v[16:17], v28, off offset:72              // 000000049DFC: DC6A0048 007C1C10
	global_store_b32 v[16:17], v29, off offset:80              // 000000049E04: DC6A0050 007C1D10
	global_store_b32 v[16:17], v30, off offset:88              // 000000049E0C: DC6A0058 007C1E10
	global_store_b32 v[16:17], v31, off offset:96              // 000000049E14: DC6A0060 007C1F10
	global_store_b32 v[16:17], v32, off offset:104             // 000000049E1C: DC6A0068 007C2010
	global_store_b32 v[16:17], v33, off offset:112             // 000000049E24: DC6A0070 007C2110
	global_store_b32 v[16:17], v34, off offset:120             // 000000049E2C: DC6A0078 007C2210
	v_mul_f32_e32 v18, v19, v104                               // 000000049E34: 1024D113
	v_mul_f32_e32 v20, v19, v105                               // 000000049E38: 1028D313
	v_mul_f32_e32 v21, v19, v106                               // 000000049E3C: 102AD513
	v_mul_f32_e32 v22, v19, v107                               // 000000049E40: 102CD713
	v_mul_f32_e32 v23, v19, v108                               // 000000049E44: 102ED913
	v_mul_f32_e32 v24, v19, v109                               // 000000049E48: 1030DB13
	v_mul_f32_e32 v25, v19, v110                               // 000000049E4C: 1032DD13
	v_mul_f32_e32 v26, v19, v111                               // 000000049E50: 1034DF13
	s_clause 0x7                                               // 000000049E54: BF850007
	global_store_b32 v[16:17], v18, off offset:128             // 000000049E58: DC6A0080 007C1210
	global_store_b32 v[16:17], v20, off offset:136             // 000000049E60: DC6A0088 007C1410
	global_store_b32 v[16:17], v21, off offset:144             // 000000049E68: DC6A0090 007C1510
	global_store_b32 v[16:17], v22, off offset:152             // 000000049E70: DC6A0098 007C1610
	global_store_b32 v[16:17], v23, off offset:160             // 000000049E78: DC6A00A0 007C1710
	global_store_b32 v[16:17], v24, off offset:168             // 000000049E80: DC6A00A8 007C1810
	global_store_b32 v[16:17], v25, off offset:176             // 000000049E88: DC6A00B0 007C1910
	global_store_b32 v[16:17], v26, off offset:184             // 000000049E90: DC6A00B8 007C1A10
	v_mul_f32_e32 v18, v19, v96                                // 000000049E98: 1024C113
	v_mul_f32_e32 v20, v19, v97                                // 000000049E9C: 1028C313
	v_mul_f32_e32 v21, v19, v98                                // 000000049EA0: 102AC513
	v_mul_f32_e32 v22, v19, v99                                // 000000049EA4: 102CC713
	v_mul_f32_e32 v23, v19, v100                               // 000000049EA8: 102EC913
	v_mul_f32_e32 v24, v19, v101                               // 000000049EAC: 1030CB13
	v_mul_f32_e32 v25, v19, v102                               // 000000049EB0: 1032CD13
	v_mul_f32_e32 v26, v19, v103                               // 000000049EB4: 1034CF13
	s_clause 0x7                                               // 000000049EB8: BF850007
	global_store_b32 v[16:17], v18, off offset:192             // 000000049EBC: DC6A00C0 007C1210
	global_store_b32 v[16:17], v20, off offset:200             // 000000049EC4: DC6A00C8 007C1410
	global_store_b32 v[16:17], v21, off offset:208             // 000000049ECC: DC6A00D0 007C1510
	global_store_b32 v[16:17], v22, off offset:216             // 000000049ED4: DC6A00D8 007C1610
	global_store_b32 v[16:17], v23, off offset:224             // 000000049EDC: DC6A00E0 007C1710
	global_store_b32 v[16:17], v24, off offset:232             // 000000049EE4: DC6A00E8 007C1810
	global_store_b32 v[16:17], v25, off offset:240             // 000000049EEC: DC6A00F0 007C1910
	global_store_b32 v[16:17], v26, off offset:248             // 000000049EF4: DC6A00F8 007C1A10
	v_mul_f32_e32 v18, v19, v88                                // 000000049EFC: 1024B113
	v_mul_f32_e32 v20, v19, v89                                // 000000049F00: 1028B313
	v_mul_f32_e32 v21, v19, v90                                // 000000049F04: 102AB513
	v_mul_f32_e32 v22, v19, v91                                // 000000049F08: 102CB713
	v_mul_f32_e32 v23, v19, v92                                // 000000049F0C: 102EB913
	v_mul_f32_e32 v24, v19, v93                                // 000000049F10: 1030BB13
	v_mul_f32_e32 v25, v19, v94                                // 000000049F14: 1032BD13
	v_mul_f32_e32 v26, v19, v95                                // 000000049F18: 1034BF13
	s_clause 0x7                                               // 000000049F1C: BF850007
	global_store_b32 v[16:17], v18, off offset:256             // 000000049F20: DC6A0100 007C1210
	global_store_b32 v[16:17], v20, off offset:264             // 000000049F28: DC6A0108 007C1410
	global_store_b32 v[16:17], v21, off offset:272             // 000000049F30: DC6A0110 007C1510
	global_store_b32 v[16:17], v22, off offset:280             // 000000049F38: DC6A0118 007C1610
	global_store_b32 v[16:17], v23, off offset:288             // 000000049F40: DC6A0120 007C1710
	global_store_b32 v[16:17], v24, off offset:296             // 000000049F48: DC6A0128 007C1810
	global_store_b32 v[16:17], v25, off offset:304             // 000000049F50: DC6A0130 007C1910
	global_store_b32 v[16:17], v26, off offset:312             // 000000049F58: DC6A0138 007C1A10
	v_mul_f32_e32 v18, v19, v80                                // 000000049F60: 1024A113
	v_mul_f32_e32 v8, v19, v8                                  // 000000049F64: 10101113
	v_mul_f32_e32 v0, v19, v0                                  // 000000049F68: 10000113
	v_mul_f32_e32 v20, v19, v81                                // 000000049F6C: 1028A313
	v_mul_f32_e32 v9, v19, v9                                  // 000000049F70: 10121313
	v_mul_f32_e32 v1, v19, v1                                  // 000000049F74: 10020313
	v_mul_f32_e32 v21, v19, v82                                // 000000049F78: 102AA513
	v_mul_f32_e32 v10, v19, v10                                // 000000049F7C: 10141513
	v_mul_f32_e32 v2, v19, v2                                  // 000000049F80: 10040513
	v_mul_f32_e32 v22, v19, v83                                // 000000049F84: 102CA713
	v_mul_f32_e32 v11, v19, v11                                // 000000049F88: 10161713
	v_mul_f32_e32 v3, v19, v3                                  // 000000049F8C: 10060713
	v_mul_f32_e32 v23, v19, v84                                // 000000049F90: 102EA913
	v_mul_f32_e32 v12, v19, v12                                // 000000049F94: 10181913
	v_mul_f32_e32 v4, v19, v4                                  // 000000049F98: 10080913
	v_mul_f32_e32 v24, v19, v85                                // 000000049F9C: 1030AB13
	v_mul_f32_e32 v25, v19, v86                                // 000000049FA0: 1032AD13
	v_mul_f32_e32 v26, v19, v87                                // 000000049FA4: 1034AF13
	s_clause 0x7                                               // 000000049FA8: BF850007
	global_store_b32 v[16:17], v18, off offset:320             // 000000049FAC: DC6A0140 007C1210
	global_store_b32 v[16:17], v20, off offset:328             // 000000049FB4: DC6A0148 007C1410
	global_store_b32 v[16:17], v21, off offset:336             // 000000049FBC: DC6A0150 007C1510
	global_store_b32 v[16:17], v22, off offset:344             // 000000049FC4: DC6A0158 007C1610
	global_store_b32 v[16:17], v23, off offset:352             // 000000049FCC: DC6A0160 007C1710
	global_store_b32 v[16:17], v24, off offset:360             // 000000049FD4: DC6A0168 007C1810
	global_store_b32 v[16:17], v25, off offset:368             // 000000049FDC: DC6A0170 007C1910
	global_store_b32 v[16:17], v26, off offset:376             // 000000049FE4: DC6A0178 007C1A10
	v_mul_f32_e32 v13, v19, v13                                // 000000049FEC: 101A1B13
	v_mul_f32_e32 v14, v19, v14                                // 000000049FF0: 101C1D13
	v_mul_f32_e32 v15, v19, v15                                // 000000049FF4: 101E1F13
	s_clause 0x7                                               // 000000049FF8: BF850007
	global_store_b32 v[16:17], v8, off offset:384              // 000000049FFC: DC6A0180 007C0810
	global_store_b32 v[16:17], v9, off offset:392              // 00000004A004: DC6A0188 007C0910
	global_store_b32 v[16:17], v10, off offset:400             // 00000004A00C: DC6A0190 007C0A10
	global_store_b32 v[16:17], v11, off offset:408             // 00000004A014: DC6A0198 007C0B10
	global_store_b32 v[16:17], v12, off offset:416             // 00000004A01C: DC6A01A0 007C0C10
	global_store_b32 v[16:17], v13, off offset:424             // 00000004A024: DC6A01A8 007C0D10
	global_store_b32 v[16:17], v14, off offset:432             // 00000004A02C: DC6A01B0 007C0E10
	global_store_b32 v[16:17], v15, off offset:440             // 00000004A034: DC6A01B8 007C0F10
	v_mul_f32_e32 v5, v19, v5                                  // 00000004A03C: 100A0B13
	v_mul_f32_e32 v6, v19, v6                                  // 00000004A040: 100C0D13
	v_mul_f32_e32 v7, v19, v7                                  // 00000004A044: 100E0F13
	s_clause 0x7                                               // 00000004A048: BF850007
	global_store_b32 v[16:17], v0, off offset:448              // 00000004A04C: DC6A01C0 007C0010
	global_store_b32 v[16:17], v1, off offset:456              // 00000004A054: DC6A01C8 007C0110
	global_store_b32 v[16:17], v2, off offset:464              // 00000004A05C: DC6A01D0 007C0210
	global_store_b32 v[16:17], v3, off offset:472              // 00000004A064: DC6A01D8 007C0310
	global_store_b32 v[16:17], v4, off offset:480              // 00000004A06C: DC6A01E0 007C0410
	global_store_b32 v[16:17], v5, off offset:488              // 00000004A074: DC6A01E8 007C0510
	global_store_b32 v[16:17], v6, off offset:496              // 00000004A07C: DC6A01F0 007C0610
	global_store_b32 v[16:17], v7, off offset:504              // 00000004A084: DC6A01F8 007C0710
	s_nop 0                                                    // 00000004A08C: BF800000
	s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)                       // 00000004A090: BFB60003
	s_endpgm                                                   // 00000004A094: BFB00000
	s_nop 0                                                    // 00000004A098: BF800000
	s_nop 0                                                    // 00000004A09C: BF800000
	s_nop 0                                                    // 00000004A0A0: BF800000
	s_nop 0                                                    // 00000004A0A4: BF800000
	s_nop 0                                                    // 00000004A0A8: BF800000
	s_nop 0                                                    // 00000004A0AC: BF800000
	s_nop 0                                                    // 00000004A0B0: BF800000
	s_nop 0                                                    // 00000004A0B4: BF800000
	s_nop 0                                                    // 00000004A0B8: BF800000
	s_nop 0                                                    // 00000004A0BC: BF800000
	s_nop 0                                                    // 00000004A0C0: BF800000
	s_nop 0                                                    // 00000004A0C4: BF800000
	s_nop 0                                                    // 00000004A0C8: BF800000
	s_nop 0                                                    // 00000004A0CC: BF800000
	s_nop 0                                                    // 00000004A0D0: BF800000
	s_nop 0                                                    // 00000004A0D4: BF800000
	s_nop 0                                                    // 00000004A0D8: BF800000
	s_nop 0                                                    // 00000004A0DC: BF800000
	s_nop 0                                                    // 00000004A0E0: BF800000
	s_nop 0                                                    // 00000004A0E4: BF800000
	s_nop 0                                                    // 00000004A0E8: BF800000
	s_nop 0                                                    // 00000004A0EC: BF800000
	s_nop 0                                                    // 00000004A0F0: BF800000
	s_nop 0                                                    // 00000004A0F4: BF800000
	s_nop 0                                                    // 00000004A0F8: BF800000
	s_nop 0                                                    // 00000004A0FC: BF800000
