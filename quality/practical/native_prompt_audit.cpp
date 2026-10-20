// CPU metadata only: actual native renderer and tokenizer, never model allocation.
#include "server/chat_template.h"
#include "server/tokenizer.h"
#include "gguf.h"
#include <fstream>
#include <iostream>
#include <stdexcept>
using nlohmann::json;
int main(int argc,char**argv){
 try{
  if(argc!=3)throw std::runtime_error("usage: native_prompt_audit MODEL.gguf cases.json");
  auto *g=gguf_init_from_file(argv[1],{true,nullptr});if(!g)throw std::runtime_error("GGUF metadata open failed");
  int key=gguf_find_key(g,"general.architecture");
  std::string arch=key>=0?gguf_get_val_str(g,key):"";gguf_free(g);
  if(arch!="deepseek41")throw std::runtime_error("audit supports only actual deepseek41 architecture");
  luce::common::Tokenizer tokenizer;if(!tokenizer.load_from_gguf(argv[1]))throw std::runtime_error("native tokenizer load failed");
  std::ifstream stream(argv[2]);json dataset;stream>>dataset;
  json out={{"schema",1},{"arch",arch},{"renderer","native-built-in"},{"thinking",false},{"tools",false},{"custom_template",false},{"bos_id",tokenizer.bos_id()},{"eos_id",tokenizer.eos_id()},{"eos_chat_id",tokenizer.eos_chat_id()},{"cases",json::array()}};
  for(const auto&row:dataset.at("cases")){
   std::vector<luce::common::ChatMessage> messages(2);messages[0].role="system";messages[0].content=dataset.at("system");messages[1].role="user";messages[1].content=row.at("prompt");
   auto text=luce::common::render_chat_template(messages,luce::common::chat_format_for_arch(arch),true,false);
   out["cases"].push_back({{"id",row.at("id")},{"rendered_prompt",text},{"prompt_token_ids",tokenizer.encode(text)}});
  }
  std::cout<<out.dump(2)<<'\n';return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}
