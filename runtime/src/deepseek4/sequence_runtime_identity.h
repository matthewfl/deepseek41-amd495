#pragma once
#include "../common/official_fp4_index.h"
#include <link.h>
#include <map>
#include <string>
#include <cstring>
extern char **environ;
namespace luce::deepseek4::sequence_quality {
inline std::string runtime_environment_identity() {
  std::map<std::string,std::string> values;
  for(char **p=environ;p && *p;++p){std::string x=*p;auto eq=x.find('=');if(eq==std::string::npos)continue;
    const auto key=x.substr(0,eq);
    if(key.rfind("LUCE_DS",0)==0 || key.rfind("GGML_",0)==0 || key.rfind("HIP_",0)==0 || key.rfind("HSA_",0)==0)
      values.emplace(key,x.substr(eq+1));
  }
  nlohmann::json j=values;auto text=j.dump();return ds41_official::detail::sha256(text.data(),text.size());
}
inline std::string loaded_build_identity() {
  // GNU build IDs from loaded ELF notes: actual loaded executable/DSOs, no path
  // trust and no bulk binary read. Missing IDs remain explicit, not invented.
  nlohmann::json builds=nlohmann::json::array();
  dl_iterate_phdr([](dl_phdr_info*info,size_t,void*arg)->int{
    auto &out=*static_cast<nlohmann::json*>(arg);std::string id;
    for(int i=0;i<info->dlpi_phnum;++i){const auto &p=info->dlpi_phdr[i];if(p.p_type!=PT_NOTE)continue;
      auto *cur=reinterpret_cast<const uint8_t*>(info->dlpi_addr+p.p_vaddr);auto *end=cur+p.p_memsz;
      while(size_t(end-cur)>=sizeof(ElfW(Nhdr))){ElfW(Nhdr) n;std::memcpy(&n,cur,sizeof(n));cur+=sizeof(n);
        const size_t names=(size_t(n.n_namesz)+3)&~size_t(3),desc=(size_t(n.n_descsz)+3)&~size_t(3);
        if(names>size_t(end-cur) || desc>size_t(end-cur)-names)break;
        if(n.n_type==NT_GNU_BUILD_ID&&n.n_namesz==4&&!std::memcmp(cur,"GNU",4)){
          static const char hex[]="0123456789abcdef";for(size_t k=0;k<n.n_descsz;++k){auto b=cur[names+k];id+=hex[b>>4];id+=hex[b&15];}
        }cur+=names+desc;
      }
    }
    out.push_back({{"image",info->dlpi_name[0]?info->dlpi_name:"<executable>"},{"gnu_build_id",id.empty()?"unavailable":id}});return 0;
  },&builds);
  auto text=builds.dump();return ds41_official::detail::sha256(text.data(),text.size());
}
} // namespace luce::deepseek4::sequence_quality
