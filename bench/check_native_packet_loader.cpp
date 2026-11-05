#include <cstdint>
#include <cstring>
#include <vector>
#include <cstdio>
#include <algorithm>
static float f32(uint32_t u){float x;std::memcpy(&x,&u,4);return x;}static uint16_t bf(float f){uint32_t u;std::memcpy(&u,&f,4);u+=0x7fff+((u>>16)&1);return u>>16;}
static uint16_t decode(unsigned c,unsigned e){constexpr float lut[8]={0,.5f,1,1.5f,2,3,4,6};float scale=f32(e==255?0x7fc00000:e?e<<23:0x00400000);return bf(scale*((c&8)?-lut[c&7]:lut[c&7]));}
int main(){size_t checked=0;for(unsigned e=0;e<256;e++)for(unsigned code=0;code<16;code++)for(unsigned pos=0;pos<8;pos++){
 uint32_t packet=0;for(unsigned j=0;j<8;j++)packet|=((code+j+16-pos)&15)<<(4*j);
 uint16_t expected[8],actual[8];uint32_t pairs[4];for(unsigned j=0;j<8;j++)expected[j]=decode((packet>>(4*j))&15,e);
 for(unsigned j=0;j<4;j++)pairs[j]=uint32_t(decode((packet>>(8*j))&15,e))|uint32_t(decode((packet>>(8*j+4))&15,e))<<16;
 std::memcpy(actual,pairs,16);if(std::memcmp(actual,expected,16))return 1;checked+=8;
 }
 for(int K:{2304,5120})for(int BM:{64,128})for(int valid:{0,1,37,64,97,128}){
 std::vector<uint8_t>w(size_t(BM)*K/2),s(size_t(BM)*K/32);for(size_t i=0;i<w.size();i++)w[i]=(i*71+19)&255;for(size_t i=0;i<s.size();i++)s[i]=(i*17+11)&255;
 for(int ks=0;ks<K/64;ks++){
 std::vector<uint16_t>a(size_t(BM)*72+16,0x1234),b=a;
 for(int tid=0;tid<256;tid++)for(int row=tid/8;row<BM;row+=32){for(int col=tid%8;col<64;col+=8){int k=ks*64+col;a[row*72+col]=row<valid?decode((w[size_t(row)*K/2+k/2]>>(4*(k&1)))&15,s[size_t(row)*K/32+k/32]):0;}
 int col=(tid%8)*8,k=ks*64+col;uint32_t q=0;if(row<valid)std::memcpy(&q,&w[size_t(row)*K/2+k/2],4);for(int j=0;j<8;j++)b[row*72+col+j]=row<valid?decode((q>>(4*j))&15,s[size_t(row)*K/32+k/32]):0;
 }if(a!=b)return 2;checked+=BM*64;
 }}printf("PASS allcodes16_scales256_packetpositions8 bits_exact; K2304_5120 BM64_128 tails0_1_37_64_97_128 allK64stages LDS_padding_canaries_exact; words%zu\n",checked);}
