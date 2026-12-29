#define N 128
#define Pages 3
using U=unsigned;
using L=unsigned long long;
#define D __device__ __forceinline__
constexpr U Stride=2*(64+N)*64;
constexpr U Prefetch=2;
D L desc(U p){return (2ull<<62)|(32ull<<32)|(1ull<<16)|(p>>4);}
D void mv(U dst,const U *p){
 asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(dst),"l"(p):"memory");
}
D void issue(U stage,U sm,const U *a,const U *b,const U *w,const U *v,U valid){
 U t=threadIdx.x,r=t/4,j=t%4;
 U dst=sm+(stage%Pages)*Stride+(r*4+(j^((r>>1)&3)))*16;
 U src=16*stage+4*j;
 #pragma unroll
 for(U u=0;u<2;u++){
  U i=r+u*32;
  U x=(i<valid?i:0)*256+src;
  mv(dst+2048*u,a+x);
  mv(dst+4096+2048*u,b+x);
 }
 #pragma unroll
 for(U u=0;u<N/32;u++){
  U i=r+u*32;
  mv(dst+8192+2048*u,w+i*256+src);
  mv(dst+8192+64*N+2048*u,v+i*256+src);
 }
 asm volatile("cp.async.commit_group;":::"memory");
}
D void dot(float* out,L x,L w){
 asm volatile("{.reg .pred p; setp.ne.b32 p,1,0; wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},%64,%65,p,1,1,0,0;}"
    :"+f"(out[0]),"+f"(out[1]),"+f"(out[2]),"+f"(out[3]),"+f"(out[4]),"+f"(out[5]),"+f"(out[6]),"+f"(out[7]),"+f"(out[8]),"+f"(out[9]),"+f"(out[10]),"+f"(out[11]),"+f"(out[12]),"+f"(out[13]),"+f"(out[14]),"+f"(out[15]),"+f"(out[16]),"+f"(out[17]),"+f"(out[18]),"+f"(out[19]),"+f"(out[20]),"+f"(out[21]),"+f"(out[22]),"+f"(out[23]),"+f"(out[24]),"+f"(out[25]),"+f"(out[26]),"+f"(out[27]),"+f"(out[28]),"+f"(out[29]),"+f"(out[30]),"+f"(out[31]),"+f"(out[32]),"+f"(out[33]),"+f"(out[34]),"+f"(out[35]),"+f"(out[36]),"+f"(out[37]),"+f"(out[38]),"+f"(out[39]),"+f"(out[40]),"+f"(out[41]),"+f"(out[42]),"+f"(out[43]),"+f"(out[44]),"+f"(out[45]),"+f"(out[46]),"+f"(out[47]),"+f"(out[48]),"+f"(out[49]),"+f"(out[50]),"+f"(out[51]),"+f"(out[52]),"+f"(out[53]),"+f"(out[54]),"+f"(out[55]),"+f"(out[56]),"+f"(out[57]),"+f"(out[58]),"+f"(out[59]),"+f"(out[60]),"+f"(out[61]),"+f"(out[62]),"+f"(out[63]):"l"(x),"l"(w):"memory");
}
D U pack(float x,float y){
 U z;asm("cvt.rn.bf16x2.f32 %0,%2,%1;":"=r"(z):"f"(x),"f"(y));return z;
}
D float gated(float a,float b){
 float e,g;asm("ex2.approx.ftz.f32 %0,%1;":"=f"(e):"f"(-b*1.4426950408889634f));
 asm("div.full.f32 %0,%1,%2;":"=f"(g):"f"(1.f),"f"(__fadd_rn(1.f,e)));
 return __fmul_rn(g,a);
}
extern "C" __global__ __launch_bounds__(128,2)
void dual(const U* a,const U* b,const U* z,const U* w,const U* v,U* out,U rows){
 extern __shared__ __align__(1024) U shared[];
 U sm=__cvta_generic_to_shared(shared);
 U row=blockIdx.y*64,col=blockIdx.x*N,valid=min(rows-row,64u);
 a+=L(row)*256;b+=L(row)*256;w+=col*256;v+=col*256;
 float c[N/2]={},g[N/2]={};
 #pragma unroll
 for(U i=0;i<Prefetch;i++)issue(i,sm,a,b,w,v,valid);
 asm volatile("wgmma.fence.sync.aligned;":::"memory");
 #pragma unroll 1
 for(U k=0;k<16;k++){
  if(k<15)asm volatile("cp.async.wait_group 1;":::"memory");
  else asm volatile("cp.async.wait_group 0;":::"memory");
  __syncthreads();
  if(k+Prefetch<16)issue(k+Prefetch,sm,a,b,w,v,valid);
  L d=desc(sm+(k%Pages)*Stride);
  dot(c,d,d+512);dot(c,d+2,d+514);
  dot(g,d+256,d+512+4*N);dot(g,d+258,d+514+4*N);
  asm volatile("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;":::"memory");
 }
 asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
 U t=threadIdx.x;
 #pragma unroll
 for(U j=0;j<2;j++){
  U r=t/32*16+(t%32)/4+8*j;
  if(r<valid){
   #pragma unroll
   for(U i=0;i<N/8;i++){
    U m=i*4+j*2; L k=L(row+r)*256+col/2+i*4+t%4;
    U old=z[k];U x=pack(gated(c[m],g[m]),gated(c[m+1],g[m+1]));
    out[k]=pack(__fadd_rn(__uint_as_float(old<<16),__uint_as_float(x<<16)),__fadd_rn(__uint_as_float(old&0xffff0000),__uint_as_float(x&0xffff0000)));
   }
  }
 }
}
