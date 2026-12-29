// PT25 / research only. SM80 NVRTC. Dense K=512 BF16 to symmetric signed bytes.
// src and q are disjoint 16B-aligned contiguous [rows,512], scale FP32 [rows].
// One CUDA warp per row, block=128, grid=(ceil(rows/4),1,1); zero dynamic shared.
// Caller clears bad[0] BEFORE the group and checks it BEFORE consuming the result.
// Nonfinite or out-of-contract rows are rejected; the asynchronous flag is sticky.
using U = unsigned;
#define QD __device__ __forceinline__
QD float component25(U w,int hi) {
    return __uint_as_float(hi?(w&0xffff0000u):(w<<16));
}
QD U byte25(float x,float s){
    int i=__float2int_rn(__fdiv_rn(x,s));
    return U(i>127?127:(i< -127?-127:i))&255u;
}
QD U quad25(U a,U b,float s){
    return byte25(component25(a,0),s)|(byte25(component25(a,1),s)<<8)|
           (byte25(component25(b,0),s)<<16)|(byte25(component25(b,1),s)<<24);
}
extern "C" __global__ __launch_bounds__(128)
void quant25(const unsigned short* __restrict__ src,signed char* __restrict__ q,
             float* __restrict__ scale,U* __restrict__ bad,int rows) {
    const U lane=threadIdx.x&31, row=blockIdx.x*4+(threadIdx.x>>5);
    if(row>=U(rows))return;
    const U i=row*32+lane;
    const uint4 a=reinterpret_cast<const uint4*>(src)[2*i];
    const uint4 b=reinterpret_cast<const uint4*>(src)[2*i+1];
    U words[8]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
    U peak=0;
    #pragma unroll
    for(int j=0;j<8;j++){
        U w=words[j]&0x7fff7fffu;
        peak=max(peak,max(w&65535u,w>>16));
    }
    peak=__reduce_max_sync(0xffffffffu,peak);
    // BF16 sign-cleared bit order also catches inf/NaN, independently of fmax NaN behavior.
    if(peak>0x4980u){ // 2^20; conservative squared-projection overflow bound
        if(!lane)atomicOr(bad,peak>=0x7f80u?1u:2u);
        reinterpret_cast<uint4*>(q)[i]=make_uint4(0,0,0,0);
        if(!lane)scale[row]=1.f;
        return;
    }
    const float s=peak?__fdiv_rn(__uint_as_float(peak<<16),127.f):1.f;
    if(!lane)scale[row]=s;
    uint4 v;
    v.x=quad25(a.x,a.y,s);v.y=quad25(a.z,a.w,s);
    v.z=quad25(b.x,b.y,s);v.w=quad25(b.z,b.w,s);
    reinterpret_cast<uint4*>(q)[i]=v;
}
