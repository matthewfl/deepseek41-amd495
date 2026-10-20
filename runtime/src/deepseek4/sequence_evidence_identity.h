#pragma once
// Bounded metadata fingerprints only. No tensor read, file IO, or restart approval.
#include "../common/official_fp4_index.h"
#include "../common/pinned_shared_owner.h"
#include <array>
#include <string_view>
namespace luce::deepseek4::sequence_quality {
using ContentId = std::array<uint8_t,32>;
inline ContentId content_id(std::string_view hex) {
  ContentId out{};
  if(hex.empty()) return out; // Legacy/test callers have explicitly unknown provenance.
  if(hex.size()!=64)throw std::invalid_argument("candidate evidence id length");
  auto nib=[](char c)->uint8_t{if(c>='0'&&c<='9')return c-'0';if(c>='a'&&c<='f')return c-'a'+10;throw std::invalid_argument("candidate evidence id hex");};
  for(size_t i=0;i<32;++i)out[i]=uint8_t((nib(hex[2*i])<<4)|nib(hex[2*i+1]));
  return out;
}
template<class T> struct EvidencePayload {
  std::shared_ptr<T> payload;
  ContentId identity;
  EvidencePayload(std::shared_ptr<T> value,ContentId id):payload(std::move(value)),identity(id){}
};
template<class T> struct AliasedEvidence { std::shared_ptr<T> payload; const ContentId *identity; };
template<class T> AliasedEvidence<T> bind_evidence_payload(
    const std::shared_ptr<luce::common::PinnedOwnerPool>&pool,std::shared_ptr<T> payload,ContentId id) {
  if(!payload)throw std::invalid_argument("null evidence payload");
  auto owner=luce::common::pinned_shared_owner<EvidencePayload<T>>(pool,std::move(payload),id);
  return {std::shared_ptr<T>(owner,owner->payload.get()),&owner->identity};
}
class RosterFingerprint {
  ds41_official::detail::Sha256Ctx hash_;
  void number(uint64_t x){uint8_t b[8];for(int i=7;i>=0;--i){b[i]=x&255;x>>=8;}ds41_official::detail::sha256_update(hash_,b,8);}
public:
  RosterFingerprint(){ds41_official::detail::sha256_init(hash_);text("ds41-frozen-roster-v1");}
  void text(std::string_view x){number(x.size());ds41_official::detail::sha256_update(hash_,reinterpret_cast<const uint8_t*>(x.data()),x.size());}
  void entry(int layer,int expert,uint8_t format,bool owned,const ContentId&id,uint64_t version){
    number(layer);number(expert);number(format);number(owned);number(version);
    ds41_official::detail::sha256_update(hash_,id.data(),id.size());
  }
  std::string finish(){return ds41_official::detail::sha256_final(hash_);}
};
} // namespace luce::deepseek4::sequence_quality
