 // Keep BOTH banks resident. The mapped bank uses the real production owner,
 // including component alignment, NonCoherent allocation, same-VA and mlock.
 luce::common::PinnedExpertBudget mapped_budget(size_t(8)<<30);
 std::vector<std::shared_ptr<luce::common::PinnedExpertStorage>> mapped_owners;
 std::vector<uint64_t> mapped_compact(6*E),mapped_native(6*E);
 auto mirror=[&](auto sizes,const auto&original,int expert,auto&table){
   auto storage=luce::common::PinnedExpertStorage::allocate_and_fill(mapped_budget,sizes,[&](size_t component,void*dst,size_t bytes){std::vector<uint8_t>temporary(bytes);CK(hipMemcpy(temporary.data(),(void*)original[component*E+expert],bytes,hipMemcpyDeviceToHost));std::memcpy(dst,temporary.data(),bytes);assert(!std::memcmp(dst,temporary.data(),bytes));});
   for(size_t component=0;component<sizes.size();++component)table[component*E+expert]=(uint64_t)storage->projection(component);
   mapped_owners.push_back(storage);
 };
 for(int e=0;e<E;++e){std::array<size_t,3>sizes={size_t(H)*ggml_row_size(GGML_TYPE_IQ2_XXS,D),size_t(H)*ggml_row_size(GGML_TYPE_IQ2_XXS,D),size_t(D)*ggml_row_size(GGML_TYPE_Q2_K,H)};mirror(sizes,compact_ptr,e,mapped_compact);}
 for(int e=0;e<48;++e){std::array<size_t,6>sizes{};for(int j=0;j<6;++j){int projection=j%3;sizes[j]=size_t(projection==2?H:D)*(projection==2?D:H)/(j<3?2:32);}mirror(sizes,native_ptr,e,mapped_native);}
 CK(hipDeviceSynchronize());
 hipPointerAttribute_t payload_attributes[2]{};
 for(int arm=0;arm<2;++arm){const auto &table=arm?mapped_compact:compact_ptr;for(int e=0;e<E;++e){hipPointerAttribute_t a;CK(hipPointerGetAttributes(&a,(void*)table[e]));if(!e)payload_attributes[arm]=a;assert(a.type==payload_attributes[arm].type&&a.isManaged==payload_attributes[arm].isManaged);if(arm){assert(a.type==hipMemoryTypeHost);assert(a.devicePointer==a.hostPointer);}else assert(a.type==hipMemoryTypeDevice&&!a.isManaged);}}
 auto mapped_hash=[&](){uint64_t h=0;for(int j=0;j<3;++j){auto type=j==2?GGML_TYPE_Q2_K:GGML_TYPE_IQ2_XXS;size_t bytes=ggml_row_size(type,j==2?H:D)*(j==2?D:H);for(int e=0;e<E;++e)h^=hash_device((void*)mapped_compact[j*E+e],bytes);}for(int e=0;e<48;++e)for(int j=0;j<6;++j){int projection=j%3;size_t bytes=size_t(projection==2?H:D)*(projection==2?D:H)/(j<3?2:32);h^=hash_device((void*)mapped_native[j*E+e],bytes);}return h;};
 const auto mapped_before=mapped_hash();assert(mapped_before==weights_before);
 fprintf(stderr,"PAYLOAD_BACKING native=hipMalloc mapped=actual_PinnedExpertStorage_NonCoherent_sameVA_mlock both_banks_resident=1 mapped_physical=%zu native_attr=%d mapped_attr=%d mapped_flags=%u bytes_exact=1\n",mapped_budget.physical_bytes(),int(payload_attributes[0].type),int(payload_attributes[1].type),payload_attributes[1].allocationFlags);
