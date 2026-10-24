#pragma once
namespace luce::common {
struct DSparkDraftBlockProfile {
 int checkpoint=5,q_cap=3;
 bool paged=false,adaptive=false,confidence=false,sampling=false,approximate=false;
 bool cluster=false,full_snapshot=false,sequential=false,overlap=false;
 bool reference_linear=false,reference_qat=false,input_rms=false;
};
inline int dspark_effective_draft_block(int requested,const DSparkDraftBlockProfile&p) {
 if(requested==0||requested==p.checkpoint)return p.checkpoint;
 // Permit the existing paired confidence controller (minimum width two),
 // or fixed width. A learned-only controller remains unqualified.
 const bool qualified=p.checkpoint==5&&(p.q_cap==3 || (p.q_cap==4&&requested==3&&p.adaptive&&p.confidence))&&p.paged&&(p.adaptive==p.confidence)&&
     !p.sampling&&!p.approximate&&!p.cluster&&!p.full_snapshot&&!p.sequential&&!p.overlap&&
     p.reference_linear&&!p.reference_qat&&!p.input_rms;
 // Head padding reserves row0; q_cap-1 proposals consume core rows0..q_cap-2.
 return qualified&&(requested==2||requested==3||requested==4)&&requested>=p.q_cap-1?requested:p.checkpoint;
}
}
