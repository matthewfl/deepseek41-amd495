#include "../native/ds41_official_fp4_index.h"
#include <iostream>
int main(int argc,char**argv) {
 try {
  if(argc!=8)throw std::runtime_error("index identity layer expert dim inter read");
  ds41_official::Index index(argv[1],argv[2],std::stoi(argv[5]),std::stoi(argv[6]));
  const auto&r=index.lookup(std::stoi(argv[3]),std::stoi(argv[4]));
  size_t payload_read=0;std::vector<std::string>hashes;
  for(const auto&p:r.parts) {
   ds41_official::OpenRange opened(p);opened.check();
   if(std::string(argv[7])=="read") {
    std::vector<uint8_t>data(p.bytes);auto hash=opened.read_into(data.data(),data.size());
    if(hash.size()!=64)throw std::runtime_error("invalid payload hash");hashes.push_back(hash);payload_read+=data.size();
   }
  }
  std::cout<<nlohmann::json({{"status","component_pass"},{"experts",index.size()},{"payload_read_bytes",payload_read},{"part_sha256",hashes}}).dump()<<"\n";
  return 0;
 } catch(const std::exception&e) {std::cerr<<e.what()<<"\n";return 1;}
}
