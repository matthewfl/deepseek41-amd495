#include "requant_draft.h"
#include <chrono>
#include <iomanip>
#include <iostream>
int main(int argc,char **argv) {
 if(argc!=4&&argc!=5){std::cerr<<"Usage: ds41-requant-draft INPUT.gguf OUTPUT.gguf THREADS(1..32) [q4_k|q8_0]\nDense MXFP8→Q4_K (default) or Q8_0 only; diagnostic proposer artifact, untouched tensors copied byte-exact.\n";return 2;}
 try {
  size_t end=0;const auto requested=std::stoul(argv[3],&end);if(requested<1||requested>32)throw std::runtime_error("threads must be1..32");const unsigned threads=requested;if(end!=std::string(argv[3]).size())throw std::runtime_error("invalid threads");
  const std::string type=argc==5?argv[4]:"q4_k";
  if(type!="q4_k"&&type!="q8_0")throw std::runtime_error("destination type must be q4_k or q8_0");
  const auto destination_type=type=="q8_0"?GGML_TYPE_Q8_0:GGML_TYPE_Q4_K;
  const auto start=std::chrono::steady_clock::now();const auto errors=ds41_requant::convert(argv[1],argv[2],threads,destination_type);
  for(const auto &e:errors)std::cout<<"{\"tensor\":"<<std::quoted(e.name)<<",\"source_bytes\":"<<e.before<<",\"output_bytes\":"<<e.after<<",\"nmse\":"<<e.squared/std::max(e.energy,1e-300)<<",\"max_abs\":"<<e.max_abs<<"}\n";
  std::cout<<"{\"conversion_wall_s\":"<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<",\"destination_type\":"<<std::quoted(type)<<",\"selected_tensors\":"<<errors.size()<<"}\n";
 }catch(const std::exception &e){std::cerr<<"requant draft: "<<e.what()<<'\n';return 1;}
}
