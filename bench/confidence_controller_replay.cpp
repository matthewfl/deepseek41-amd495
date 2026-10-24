// Pure CPU replay of the actual controller on teacher-forced captured states.
#include "common/adaptive_spec_width.h"
#include <iostream>
#include <iomanip>
#include <cstdlib>
using luce::common::AdaptiveSpecWidth;
int main(int argc,char**argv){
 if(argc!=3)return 2;
 const float c2=std::atof(argv[1]),c3=std::atof(argv[2]);
 if(!(c2>0&&c3>0))return 2;
 auto make=[&]{AdaptiveSpecWidth c(3,2,true);c.set_relative_costs({0,0,c2,c3});return c;};
 auto controller=make();
 float p1,p2;int accepted;char command;
 std::cout<<std::setprecision(9);
 while(std::cin>>command){
  if(command=='R'){controller=make();continue;}
  if(command!='S'||!(std::cin>>p1>>p2>>accepted)||accepted<0||accepted>2)return 2;
  const std::vector<float> probabilities{p1,p2};
  const int q=controller.next_width_cost_aware(probabilities,3);
  const int output=1+std::min(accepted,q-1);
  std::cout<<q<<' '<<output<<' '<<(q==2?c2:c3)<<' '
           <<controller.confidence_scale(1)<<' '<<controller.confidence_scale(2)<<'\n';
  // Synthetic mechanical cost is fixed by width; outcomes only from the
  // offered prefix. No unoffered acceptance is revealed to the controller.
  controller.observe(output,q,q==2?c2:c3);
  controller.observe_confidence(probabilities,output,q);
 }
}
