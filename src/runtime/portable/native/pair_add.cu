// Fresh BF16 residual after the complete transition. Never accumulate
// into the input or use a GEMM beta term. Both operands are already BF16.
using U=unsigned;
__device__ __forceinline__ float value(U pair,unsigned shift){
    return __uint_as_float((pair<<shift)&0xffff0000u);
}
extern "C" __global__ void pair_add(const U* __restrict__ z,
                                    const U* __restrict__ update,
                                    U* __restrict__ out, U pairs){
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=pairs)return;
    U a=z[i],b=update[i],result;
    float x=__fadd_rn(value(a,16),value(b,16));
    float y=__fadd_rn(value(a,0),value(b,0));
    asm("cvt.rn.bf16x2.f32 %0,%2,%1;":"=r"(result):"f"(x),"f"(y));
    out[i]=result;
}
