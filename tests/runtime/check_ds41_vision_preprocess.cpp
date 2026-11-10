#include "deepseek4/deepseek4_vision_preprocess.h"
#include <cassert>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
using namespace luce::vision;
int main(int argc,char **argv) {
    if(argc==4) {
        ResizePlan p; auto status=plan_image(std::stoul(argv[1]),std::stoul(argv[2]),p);
        assert(status); ImageLayout l; assert(build_image_layout(p.aligner_rows,p.aligner_cols,std::stoull(argv[3]),l));
        std::cout<<p.resized_width<<' '<<p.resized_height<<' '<<p.vit_rows<<' '<<p.vit_cols<<' '<<p.aligner_rows<<' '<<p.aligner_cols<<' '<<l.types.size()<<'\n';
        for(auto t:l.types)std::cout<<int(t)<<' ';std::cout<<'\n';
        for(auto n:l.permutation)std::cout<<n<<' ';std::cout<<'\n';return 0;
    }
    if(argc==6 && std::string(argv[1])=="--rgb") {
        unsigned w=std::stoul(argv[2]),h=std::stoul(argv[3]);std::ifstream file(argv[4],std::ios::binary);
        std::vector<uint8_t> raw((std::istreambuf_iterator<char>(file)),{});
        auto result=preprocess_rgb({w,h,raw.data(),raw.size()},17);assert(result);
        std::ofstream rgb(std::string(argv[5])+".rgb",std::ios::binary);rgb.write(reinterpret_cast<char*>(result.image.resized_rgb.data()),result.image.resized_rgb.size());
        std::ofstream patches(std::string(argv[5])+".bf16",std::ios::binary);patches.write(reinterpret_cast<char*>(result.image.patches_bf16.data()),result.image.patches_bf16.size()*2);return 0;
    }
    PreprocessConfig c;assert(c.max_tokens==1024 && c.min_pixels==295936 && c.max_aspect_ratio==0 && c.compress_pad_to==1);
    ImageLayout l; assert(build_image_layout(1,1,3,l)); assert(l.types==std::vector<ImageTokenType>({ImageTokenType::Start,ImageTokenType::Image,ImageTokenType::Newline,ImageTokenType::End}));assert(l.span.block_begin==3 && l.span.visible_begin==3 && l.span.visible_end==7 && l.span.block_end==7);
    assert(build_image_layout(3,2,19,l));assert(l.types.size()==11);assert(l.permutation==std::vector<int64_t>({0,1,2,3,4,5}));
    assert(build_image_layout(1,1021,0,l));assert(l.types.size()==1024);assert(!build_image_layout(1,1022,0,l));assert(!build_image_layout(1,1,std::numeric_limits<uint64_t>::max()-2,l));
    c.max_tokens=384;assert(!validate_config(c));c={};c.compress_pad_to=4;assert(!validate_config(c));
    ResizePlan invalid;assert(!plan_image(0,1,invalid));
    std::cout<<"PASS V4.1 layout, exact-budget, overflow and old-config rejection\n";
}
