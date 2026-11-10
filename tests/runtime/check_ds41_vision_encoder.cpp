// Standalone actual-checkpoint qualification, no language model or server.
#include "deepseek4/deepseek4_vision.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
using Clock=std::chrono::steady_clock;
static double seconds(Clock::time_point begin){return std::chrono::duration<double>(Clock::now()-begin).count();}
static void check(bool v,const std::string&e){if(!v)throw std::runtime_error(e);}
int main(int argc,char**argv){try{
 check(argc==5 || (argc==6 && std::string(argv[5])=="--no-observer"),"usage: check-encoder vision.gguf patch_height patch_width output_dir [--no-observer]");
 const bool observe=argc==5;
 const int h=std::stoi(argv[2]),w=std::stoi(argv[3]);const size_t n=size_t(h)*w;
 std::filesystem::create_directories(argv[4]);std::string error;
 auto start=Clock::now();check(luce::vision::VisionRuntime::validate_artifact(argv[1],5120,129280,error),error);
 std::cout<<"METADATA seconds="<<seconds(start)<<std::endl;
 auto backend=ggml_backend_cuda_init(0);check(backend,"HIP init failed");
 {
 luce::vision::VisionRuntime runtime;start=Clock::now();check(runtime.load(argv[1],backend,5120,129280,error),error);
 std::cout<<"LOAD seconds="<<seconds(start)<<" weight_bytes="<<runtime.weight_bytes()<<std::endl;
 std::vector<float> input(n*588);for(size_t i=0;i<input.size();++i)input[i]=float(int((i*73+19)%257)-128)/128.f;
 std::ofstream patches(std::string(argv[4])+"/patches.f32",std::ios::binary);patches.write((char*)input.data(),input.size()*4);patches.close();
 std::ofstream manifest(std::string(argv[4])+"/stages.tsv");int count=0;
 auto observer=[&](const std::string&name,const std::vector<int64_t>&shape,const std::vector<float>&values){
  for(float f:values){uint32_t b;std::memcpy(&b,&f,4);check(std::isfinite(f),name+" nonfinite");check((b&65535)==0,name+" not BF16-valued");}
  manifest<<name<<'\t';for(auto d:shape)manifest<<d<<',';manifest<<'\t'<<values.size()<<'\n';manifest.flush();
  std::ofstream file(std::string(argv[4])+"/"+name+".f32",std::ios::binary);file.write((const char*)values.data(),values.size()*4);++count;
 };
 luce::vision::VisionOutput output;start=Clock::now();check(runtime.encode(input,{h,w},output,error,true,observe?luce::vision::StageObserver(observer):luce::vision::StageObserver{}),error);
 for(const auto * values:{&output.features,&output.embeddings})for(float f:*values){uint32_t b;std::memcpy(&b,&f,4);check(std::isfinite(f)&&(b&65535)==0,"final/features not finite BF16");}
 const double elapsed=seconds(start);check(output.columns==5120&&output.rows==((h+2)/3)*((w+2)/3),"output shape");
 std::cout<<"ENCODE diagnostic_seconds="<<elapsed<<" rows="<<output.rows<<" columns="<<output.columns<<" stages="<<count<<" scratch_bytes="<<runtime.scratch_bytes()<<std::endl;
 std::vector<float> marker;for(auto id:{luce::vision::Sentinel::Start,luce::vision::Sentinel::Newline,luce::vision::Sentinel::End,luce::vision::Sentinel::Pad}){check(runtime.sentinel(id,marker,error),error);check(marker.size()==5120,"marker width");for(float f:marker)check(std::isfinite(f),"marker finite");}
 runtime.release_scratch();std::cout<<"RELEASE scratch_bytes="<<runtime.scratch_bytes()<<std::endl;
 // Timing excludes diagnostic exports/observer; all arithmetic and host transfers remain.
 start=Clock::now();check(runtime.encode(input,{h,w},output,error),error);
 std::cout<<"ENCODE seconds="<<seconds(start)<<" scratch_bytes="<<runtime.scratch_bytes()<<" PASS finite+BF16 stages+sentinels"<<std::endl;
 }
 ggml_backend_free(backend);return 0;
 }catch(const std::exception&e){std::cerr<<"FAIL "<<e.what()<<std::endl;return 1;}}
