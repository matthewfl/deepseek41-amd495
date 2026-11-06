; ModuleID = 'probe.hip'
source_filename = "probe.hip"
target datalayout = "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"

@_ZZ10old_kernelE7counter = internal addrspace(3) global i32 undef, align 4
@_ZZ10old_kernelE7payload = internal unnamed_addr addrspace(3) global [256 x i32] undef, align 16
@_ZZ12local_kernelE7counter = internal addrspace(3) global i32 undef, align 4
@_ZZ12local_kernelE7payload = internal unnamed_addr addrspace(3) global [256 x i32] undef, align 16
@__hip_cuid_9f401fb9f0aea783 = addrspace(1) global i8 0
@llvm.compiler.used = appending addrspace(1) global [8 x ptr] [ptr addrspacecast (ptr addrspace(1) @__hip_cuid_9f401fb9f0aea783 to ptr), ptr @local_acquire, ptr @local_arrive, ptr @local_handoff, ptr @local_release, ptr @old_acquire, ptr @old_arrive, ptr @old_release], section "llvm.metadata"

; Function Attrs: mustprogress nofree noinline norecurse nounwind willreturn memory(argmem: readwrite)
define internal i32 @old_acquire(ptr addrspace(3) noundef readonly captures(none) %0) #0 {
  %2 = load atomic i32, ptr addrspace(3) %0 syncscope("workgroup") acquire, align 4
  ret i32 %2
}

; Function Attrs: mustprogress nofree noinline norecurse nounwind willreturn memory(argmem: readwrite)
define internal void @old_release(ptr addrspace(3) noundef writeonly captures(none) %0, i32 noundef %1) #0 {
  store atomic i32 %1, ptr addrspace(3) %0 syncscope("workgroup") release, align 4
  ret void
}

; Function Attrs: mustprogress nofree noinline norecurse nounwind willreturn memory(argmem: readwrite)
define internal i32 @old_arrive(ptr addrspace(3) noundef captures(none) %0) #0 {
  %2 = atomicrmw add ptr addrspace(3) %0, i32 1 syncscope("workgroup") acq_rel, align 4, !amdgpu.no.fine.grained.memory !5, !amdgpu.no.remote.memory !5
  ret i32 %2
}

; Function Attrs: mustprogress nofree noinline norecurse nounwind willreturn
define internal i32 @local_acquire(ptr addrspace(3) noundef readonly captures(none) %0) #1 {
  %2 = load atomic i32, ptr addrspace(3) %0 syncscope("workgroup") monotonic, align 4
  fence syncscope("workgroup") acquire, !mmra !6
  ret i32 %2
}

; Function Attrs: mustprogress nofree noinline norecurse nounwind willreturn
define internal void @local_release(ptr addrspace(3) noundef writeonly captures(none) %0, i32 noundef %1) #1 {
  fence syncscope("workgroup") release, !mmra !6
  store atomic i32 %1, ptr addrspace(3) %0 syncscope("workgroup") monotonic, align 4
  ret void
}

; Function Attrs: mustprogress nofree noinline norecurse nounwind willreturn
define internal i32 @local_arrive(ptr addrspace(3) noundef captures(none) %0) #1 {
  fence syncscope("workgroup") release, !mmra !6
  %2 = atomicrmw add ptr addrspace(3) %0, i32 1 syncscope("workgroup") monotonic, align 4, !amdgpu.no.fine.grained.memory !5, !amdgpu.no.remote.memory !5
  fence syncscope("workgroup") acquire, !mmra !6
  ret i32 %2
}

; Function Attrs: mustprogress nofree noinline norecurse nounwind willreturn
define internal i32 @local_handoff(ptr addrspace(3) noundef captures(none) %0, ptr addrspace(3) noundef captures(none) initializes((0, 4)) %1, i32 noundef %2) #1 {
  store i32 %2, ptr addrspace(3) %1, align 4, !tbaa !7
  fence syncscope("workgroup") release, !mmra !6
  %4 = atomicrmw add ptr addrspace(3) %0, i32 1 syncscope("workgroup") monotonic, align 4, !amdgpu.no.fine.grained.memory !5, !amdgpu.no.remote.memory !5
  fence syncscope("workgroup") acquire, !mmra !6
  %5 = load i32, ptr addrspace(3) %1, align 4, !tbaa !7
  %6 = add i32 %5, %4
  ret i32 %6
}

; Function Attrs: mustprogress nofree norecurse nounwind willreturn memory(readwrite, inaccessiblemem: none)
define protected amdgpu_kernel void @old_kernel(ptr addrspace(1) noundef writeonly captures(none) %0, ptr addrspace(1) noundef readonly captures(none) %1) local_unnamed_addr #2 {
  %3 = tail call i32 @llvm.amdgcn.workitem.id.x()
  %4 = zext nneg i32 %3 to i64
  %5 = getelementptr inbounds nuw i32, ptr addrspace(1) %1, i64 %4
  %6 = load i32, ptr addrspace(1) %5, align 4, !tbaa !7
  %7 = getelementptr inbounds nuw i32, ptr addrspace(3) @_ZZ10old_kernelE7payload, i32 %3
  store i32 %3, ptr addrspace(3) %7, align 4, !tbaa !7
  %8 = atomicrmw add ptr addrspace(3) @_ZZ10old_kernelE7counter, i32 1 syncscope("workgroup") release, align 4, !noalias.addrspace !11, !amdgpu.no.fine.grained.memory !5, !amdgpu.no.remote.memory !5
  %9 = load atomic i32, ptr addrspace(3) @_ZZ10old_kernelE7counter syncscope("workgroup") acquire, align 4
  %10 = add nuw nsw i32 %3, 1
  %11 = and i32 %10, 255
  %12 = getelementptr inbounds nuw i32, ptr addrspace(3) @_ZZ10old_kernelE7payload, i32 %11
  %13 = load i32, ptr addrspace(3) %12, align 4, !tbaa !7
  %14 = atomicrmw add ptr addrspace(3) @_ZZ10old_kernelE7counter, i32 1 syncscope("workgroup") acq_rel, align 4, !noalias.addrspace !11, !amdgpu.no.fine.grained.memory !5, !amdgpu.no.remote.memory !5
  %15 = add i32 %8, %6
  %16 = add i32 %15, %9
  %17 = add i32 %16, %13
  %18 = getelementptr inbounds nuw i32, ptr addrspace(1) %0, i64 %4
  store i32 %17, ptr addrspace(1) %18, align 4, !tbaa !7
  ret void
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 0, 1024) i32 @llvm.amdgcn.workitem.id.x() #3

; Function Attrs: mustprogress nofree norecurse nounwind willreturn
define protected amdgpu_kernel void @local_kernel(ptr addrspace(1) noundef writeonly captures(none) %0, ptr addrspace(1) noundef readonly captures(none) %1) local_unnamed_addr #4 {
  %3 = tail call i32 @llvm.amdgcn.workitem.id.x()
  %4 = zext nneg i32 %3 to i64
  %5 = getelementptr inbounds nuw i32, ptr addrspace(1) %1, i64 %4
  %6 = load i32, ptr addrspace(1) %5, align 4, !tbaa !7
  %7 = getelementptr inbounds nuw i32, ptr addrspace(3) @_ZZ12local_kernelE7payload, i32 %3
  store i32 %3, ptr addrspace(3) %7, align 4, !tbaa !7
  fence syncscope("workgroup") release, !mmra !6
  %8 = atomicrmw add ptr addrspace(3) @_ZZ12local_kernelE7counter, i32 1 syncscope("workgroup") monotonic, align 4, !noalias.addrspace !11, !amdgpu.no.fine.grained.memory !5, !amdgpu.no.remote.memory !5
  %9 = load atomic i32, ptr addrspace(3) @_ZZ12local_kernelE7counter syncscope("workgroup") monotonic, align 4
  fence syncscope("workgroup") acquire, !mmra !6
  %10 = add nuw nsw i32 %3, 1
  %11 = and i32 %10, 255
  %12 = getelementptr inbounds nuw i32, ptr addrspace(3) @_ZZ12local_kernelE7payload, i32 %11
  %13 = load i32, ptr addrspace(3) %12, align 4, !tbaa !7
  fence syncscope("workgroup") release, !mmra !6
  %14 = atomicrmw add ptr addrspace(3) @_ZZ12local_kernelE7counter, i32 1 syncscope("workgroup") monotonic, align 4, !noalias.addrspace !11, !amdgpu.no.fine.grained.memory !5, !amdgpu.no.remote.memory !5
  %15 = add i32 %8, %6
  %16 = add i32 %15, %9
  %17 = add i32 %16, %13
  %18 = getelementptr inbounds nuw i32, ptr addrspace(1) %0, i64 %4
  store i32 %17, ptr addrspace(1) %18, align 4, !tbaa !7
  ret void
}

attributes #0 = { mustprogress nofree noinline norecurse nounwind willreturn memory(argmem: readwrite) "amdgpu-agpr-alloc"="0" "amdgpu-no-cluster-id-x" "amdgpu-no-cluster-id-y" "amdgpu-no-cluster-id-z" "amdgpu-no-completion-action" "amdgpu-no-default-queue" "amdgpu-no-dispatch-id" "amdgpu-no-dispatch-ptr" "amdgpu-no-flat-scratch-init" "amdgpu-no-heap-ptr" "amdgpu-no-hostcall-ptr" "amdgpu-no-implicitarg-ptr" "amdgpu-no-lds-kernel-id" "amdgpu-no-multigrid-sync-arg" "amdgpu-no-queue-ptr" "amdgpu-no-workgroup-id-x" "amdgpu-no-workgroup-id-y" "amdgpu-no-workgroup-id-z" "amdgpu-no-workitem-id-x" "amdgpu-no-workitem-id-y" "amdgpu-no-workitem-id-z" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="gfx1151" "target-features"="+16-bit-insts,+atomic-fadd-rtn-insts,+atomic-fmin-fmax-global-f32,+ci-insts,+dl-insts,+dot10-insts,+dot12-insts,+dot5-insts,+dot7-insts,+dot8-insts,+dot9-insts,+dpp,+gfx10-3-insts,+gfx10-insts,+gfx11-insts,+gfx8-insts,+gfx9-insts,+wavefrontsize32" "uniform-work-group-size"="false" }
attributes #1 = { mustprogress nofree noinline norecurse nounwind willreturn "amdgpu-agpr-alloc"="0" "amdgpu-no-cluster-id-x" "amdgpu-no-cluster-id-y" "amdgpu-no-cluster-id-z" "amdgpu-no-completion-action" "amdgpu-no-default-queue" "amdgpu-no-dispatch-id" "amdgpu-no-dispatch-ptr" "amdgpu-no-flat-scratch-init" "amdgpu-no-heap-ptr" "amdgpu-no-hostcall-ptr" "amdgpu-no-implicitarg-ptr" "amdgpu-no-lds-kernel-id" "amdgpu-no-multigrid-sync-arg" "amdgpu-no-queue-ptr" "amdgpu-no-workgroup-id-x" "amdgpu-no-workgroup-id-y" "amdgpu-no-workgroup-id-z" "amdgpu-no-workitem-id-x" "amdgpu-no-workitem-id-y" "amdgpu-no-workitem-id-z" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="gfx1151" "target-features"="+16-bit-insts,+atomic-fadd-rtn-insts,+atomic-fmin-fmax-global-f32,+ci-insts,+dl-insts,+dot10-insts,+dot12-insts,+dot5-insts,+dot7-insts,+dot8-insts,+dot9-insts,+dpp,+gfx10-3-insts,+gfx10-insts,+gfx11-insts,+gfx8-insts,+gfx9-insts,+wavefrontsize32" "uniform-work-group-size"="false" }
attributes #2 = { mustprogress nofree norecurse nounwind willreturn memory(readwrite, inaccessiblemem: none) "amdgpu-agpr-alloc"="0" "amdgpu-flat-work-group-size"="1,1024" "amdgpu-no-cluster-id-x" "amdgpu-no-cluster-id-y" "amdgpu-no-cluster-id-z" "amdgpu-no-completion-action" "amdgpu-no-default-queue" "amdgpu-no-dispatch-id" "amdgpu-no-dispatch-ptr" "amdgpu-no-flat-scratch-init" "amdgpu-no-heap-ptr" "amdgpu-no-hostcall-ptr" "amdgpu-no-implicitarg-ptr" "amdgpu-no-lds-kernel-id" "amdgpu-no-multigrid-sync-arg" "amdgpu-no-queue-ptr" "amdgpu-no-workgroup-id-x" "amdgpu-no-workgroup-id-y" "amdgpu-no-workgroup-id-z" "amdgpu-no-workitem-id-x" "amdgpu-no-workitem-id-y" "amdgpu-no-workitem-id-z" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="gfx1151" "target-features"="+16-bit-insts,+atomic-fadd-rtn-insts,+atomic-fmin-fmax-global-f32,+ci-insts,+dl-insts,+dot10-insts,+dot12-insts,+dot5-insts,+dot7-insts,+dot8-insts,+dot9-insts,+dpp,+gfx10-3-insts,+gfx10-insts,+gfx11-insts,+gfx8-insts,+gfx9-insts,+wavefrontsize32" "uniform-work-group-size"="true" }
attributes #3 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #4 = { mustprogress nofree norecurse nounwind willreturn "amdgpu-agpr-alloc"="0" "amdgpu-flat-work-group-size"="1,1024" "amdgpu-no-cluster-id-x" "amdgpu-no-cluster-id-y" "amdgpu-no-cluster-id-z" "amdgpu-no-completion-action" "amdgpu-no-default-queue" "amdgpu-no-dispatch-id" "amdgpu-no-dispatch-ptr" "amdgpu-no-flat-scratch-init" "amdgpu-no-heap-ptr" "amdgpu-no-hostcall-ptr" "amdgpu-no-implicitarg-ptr" "amdgpu-no-lds-kernel-id" "amdgpu-no-multigrid-sync-arg" "amdgpu-no-queue-ptr" "amdgpu-no-workgroup-id-x" "amdgpu-no-workgroup-id-y" "amdgpu-no-workgroup-id-z" "amdgpu-no-workitem-id-x" "amdgpu-no-workitem-id-y" "amdgpu-no-workitem-id-z" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="gfx1151" "target-features"="+16-bit-insts,+atomic-fadd-rtn-insts,+atomic-fmin-fmax-global-f32,+ci-insts,+dl-insts,+dot10-insts,+dot12-insts,+dot5-insts,+dot7-insts,+dot8-insts,+dot9-insts,+dpp,+gfx10-3-insts,+gfx10-insts,+gfx11-insts,+gfx8-insts,+gfx9-insts,+wavefrontsize32" "uniform-work-group-size"="true" }

!llvm.module.flags = !{!0, !1, !2, !3}
!llvm.ident = !{!4}

!0 = !{i32 1, !"amdhsa_code_object_version", i32 600}
!1 = !{i32 1, !"amdgpu_printf_kind", !"hostcall"}
!2 = !{i32 1, !"wchar_size", i32 4}
!3 = !{i32 8, !"PIC Level", i32 2}
!4 = !{!"AMD clang version 22.0.0git (/srcdest/rocm-llvm f58b06dce1f9c15707c5f808fd002e18c2accf7e)"}
!5 = !{}
!6 = !{!"amdgpu-synchronize-as", !"local"}
!7 = !{!8, !8, i64 0}
!8 = !{!"int", !9, i64 0}
!9 = !{!"omnipotent char", !10, i64 0}
!10 = !{!"Simple C++ TBAA"}
!11 = !{i32 5, i32 6}
