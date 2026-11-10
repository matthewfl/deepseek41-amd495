#include "common/vision/image_decode.h"
#include <cstdio>
#include <jpeglib.h>
#include <lodepng.h>
#include <cassert>
#include <cstdlib>
#include <vector>
using namespace luce::vision;
int main() {
    std::vector<unsigned char> rgb(16*16*3);
    for(size_t i=0;i<rgb.size();i+=3){rgb[i]=230;rgb[i+1]=20;rgb[i+2]=40;}
    unsigned char *png=nullptr; size_t png_size=0;
    assert(lodepng_encode24(&png,&png_size,rgb.data(),16,16)==0);
    auto decoded=decode_image({png,png_size});
    assert(decoded && decoded.image.width==16 && decoded.image.height==16 && decoded.image.pixels==rgb);
    DecodeLimits limits; limits.max_decoded_pixels=255;
    assert(decode_image({png,png_size},limits).status.code==DecodeError::DecodedTooLarge);
    limits={}; limits.max_encoded_bytes=png_size-1;
    assert(decode_image({png,png_size},limits).status.code==DecodeError::EncodedTooLarge);
    free(png);
    jpeg_compress_struct jpeg{};jpeg_error_mgr error{};jpeg.err=jpeg_std_error(&error);
    jpeg_create_compress(&jpeg); unsigned char *jpg=nullptr; unsigned long jpg_size=0;
    jpeg_mem_dest(&jpeg,&jpg,&jpg_size);jpeg.image_width=16;jpeg.image_height=16;
    jpeg.input_components=3;jpeg.in_color_space=JCS_RGB;jpeg_set_defaults(&jpeg);
    jpeg_set_quality(&jpeg,100,TRUE);jpeg_start_compress(&jpeg,TRUE);
    while(jpeg.next_scanline<jpeg.image_height){JSAMPROW row=rgb.data()+jpeg.next_scanline*16*3;jpeg_write_scanlines(&jpeg,&row,1);}
    jpeg_finish_compress(&jpeg);jpeg_destroy_compress(&jpeg);
    decoded=decode_image({jpg,jpg_size});assert(decoded && decoded.image.width==16 && decoded.image.height==16);
    for(size_t i=0;i<rgb.size();++i)assert(std::abs(int(decoded.image.pixels[i])-int(rgb[i]))<=2);
    limits={};limits.max_decoded_pixels=255;
    assert(decode_image({jpg,jpg_size},limits).status.code==DecodeError::DecodedTooLarge);
    assert(!decode_image({jpg,20}));free(jpg);
    const unsigned char bad[]={0,1,2,3};assert(!decode_image({bad,sizeof(bad)}));assert(!decode_image({nullptr,0}));
    puts("PASS actual PNG/JPEG decoding, RGB pixels, allocation bounds and malformed input");
}
