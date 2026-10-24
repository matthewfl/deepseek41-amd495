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
 const bool qualified=p.checkpoint==5&&p.q_cap==3&&p.paged&&!p.adaptive&&!p.confidence&&
     !p.sampling&&!p.approximate&&!p.cluster&&!p.full_snapshot&&!p.sequential&&!p.overlap&&
     p.reference_linear&&!p.reference_qat&&!p.input_rms;
 return qualified&&(requested==3||requested==4)&&requested>=p.q_cap?requested:p.checkpoint;
}
}
