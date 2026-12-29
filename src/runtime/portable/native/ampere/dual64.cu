#define NC 64
#define RES 3
// SM80. Columns = (grid.x/4)*128, rows = actual flattened input.
using U = unsigned;
using I8 = signed char;
#define PD __device__ __forceinline__

// Rotate 16-byte vectors: contiguous 8-row ldmatrix groups hit all 32 banks.
PD U vec25(U row,U vec) { return row*4+(vec^((row>>1)&3)); }
PD void copy25(U dst,const I8* ptr){
    asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(dst),"l"(ptr):"memory");
}
PD void feed25(U arena,U page,const I8* x,const I8* w,U first,U left,U tid){
    const U dest=arena+(page&3)*16384;
    const U v=tid&3;
    #pragma unroll
    for(U i=0;i<4;i++){
        const U r=tid/4+i*32;
        const U offset=page*64+v*16;
        const U line=dest+vec25(r,v)*16;
        // Inactive rows use one in-bounds row and never publish their accumulator.
        copy25(line,x+(first+(r<left?r:0))*512+offset);
        copy25(line+8192,w+r*512+offset);
    }
    asm volatile("cp.async.commit_group;":::"memory");
}
PD void read25(U (&a)[4],U p){
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
        :"=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]):"r"(p));
}
PD void mma25(int (&c)[4],const U* a,const U* b){
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
         "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
         :"+r"(c[0]),"+r"(c[1]),"+r"(c[2]),"+r"(c[3])
         :"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
}
PD U pair25(float lo,float hi){
    U v;asm("cvt.rn.bf16x2.f32 %0,%2,%1;":"=r"(v):"f"(lo),"f"(hi));return v;
}
PD float unscale25(int a,float x,float w){
    // As specified: do not form x*w first (underflow), and do not fold these.
    return __fmul_rn(__fmul_rn(__int2float_rn(a),x),w);
}
// Two independent input activations, K=512. FP32 reduction scales, BF16 update and skip.
constexpr U NR=64, PAGE=2*(NR+NC)*64;
PD void stream(U base,U st,const I8 *in,const I8 *post,const I8 *gw,const I8 *ow,U rows){
    const U t=threadIdx.x;
    const U line=t/4,col=t%4;
    U dst=base+st%3*PAGE+vec25(line,col)*16;
    U offset=st*64+col*16;
    #pragma unroll
    for(U k=0;k<NC/32;k++){
        const U r=line+32*k;
        const U src=(r<rows?r:0)*512+offset;
        if(k<2){
            copy25(dst+k*2048,post+src);
            copy25(dst+k*2048+NR*64,in+src);
        }
        copy25(dst+k*2048+NR*128,ow+r*512+offset);
        copy25(dst+k*2048+NR*128+NC*64,gw+r*512+offset);
    }
    asm volatile("cp.async.commit_group;":::"memory");
}
extern "C" __global__ __launch_bounds__(128,RES)
void dual(const I8* __restrict__ post,const I8* __restrict__ in,
          const float *sp,const float* si,const I8 *ow,const I8 *gw,
          const float *so,const float *sg,const unsigned short* z,unsigned short* out,int rows){
    extern __shared__ __align__(16) U work[];
    const U t=threadIdx.x, lane=t%32, warp=t/32;
    const U r0=blockIdx.y*NR, c0=blockIdx.x*NC;
    const U rOff=(warp>>1)*32,cOff=(warp&1)*(NC/2);
    U base=__cvta_generic_to_shared(work);
    post+=r0*512;in+=r0*512;ow+=c0*512;gw+=c0*512;
    const U valid=U(rows)-r0;
    #pragma unroll
    for(U st=0;st<2;st++)stream(base,st,in,post,gw,ow,valid);
    const U ax=vec25(rOff+lane%16,lane/16)*16;
    const U bx=NR*128+vec25(cOff+lane%8+lane/16*8,(lane/8)%2)*16;
    constexpr U J=NC/16;
    int acc[2][2][J][4]={};
    #pragma unroll
    for(U st=0;st<8;st++){
        if(st<7)asm volatile("cp.async.wait_group 1;":::"memory");
        else asm volatile("cp.async.wait_group 0;":::"memory");
        __syncthreads();
        if(st<6)stream(base,st+2,in,post,gw,ow,valid);
        const U page=base+st%3*PAGE;
        #pragma unroll
        for(U half=0;half<2;half++){
            #pragma unroll
            for(U side=0;side<2;side++){
                U a[2][4],b[J/2][4];
                #pragma unroll
                for(U u=0;u<2;u++)read25(a[u],page+side*NR*64+(ax^(half*32))+u*1024);
                #pragma unroll
                for(U v=0;v<J/2;v++)read25(b[v],page+side*NC*64+(bx^(half*32))+v*1024);
                #pragma unroll
                for(U u=0;u<2;u++){
                    #pragma unroll
                    for(U v=0;v<J;v++){
                        U j=u?J-1-v:v;
                        mma25(acc[side][u][j],a[u],b[j/2]+2*(j%2));
                    }
                }
            }
        }
    }
    __syncthreads();
    U* tmp=work+warp*32*J*4;
    #pragma unroll
    for(U rr=0;rr<4;rr++){
        U r=lane/4+rr*8;
        U row=r0+rOff+r;
        U input=row<U(rows)?row:0;
        float ps=sp[input],gs=si[input];
        #pragma unroll
        for(U j=0;j<J;j++){
            U col=c0+cOff+j*8+lane%4*2;
            float2 os=*reinterpret_cast<const float2*>(so+col);
            float2 gateScale=*reinterpret_cast<const float2*>(sg+col);
            float u[2];
            #pragma unroll
            for(U v=0;v<2;v++){
                U index=2*(rr%2)+v;
                float p=unscale25(acc[0][rr/2][j][index],ps,v?os.y:os.x);
                float g=unscale25(acc[1][rr/2][j][index],gs,v?gateScale.y:gateScale.x);
                float exp,gate;
                asm("ex2.approx.ftz.f32 %0,%1;":"=f"(exp):"f"(-g*1.4426950408889634f));
                asm("div.full.f32 %0,%1,%2;":"=f"(gate):"f"(1.f),"f"(__fadd_rn(1.f,exp)));
                u[v]=__fmul_rn(p,gate);
            }
            tmp[4*(r*J+(j^(r%J)))+lane%4]=pair25(u[0],u[1]);
        }
    }
    __syncwarp();
    #pragma unroll
    for(U i=0;i<J;i++){
        U r=lane/J+i*(32/J),j=lane%J;
        U row=r0+rOff+r;
        if(row<U(rows)){
            U idx=row*64+(c0+cOff)/8+j;
            uint4 a=reinterpret_cast<const uint4*>(z)[idx];
            uint4 b=reinterpret_cast<const uint4*>(tmp)[r*J+(j^(r%J))];
            uint4 q;
            asm("fma.rn.bf16x2 %0,%1,%3,%2;":"=r"(q.x):"r"(a.x),"r"(b.x),"r"(0x3f803f80u));
            asm("fma.rn.bf16x2 %0,%1,%3,%2;":"=r"(q.y):"r"(a.y),"r"(b.y),"r"(0x3f803f80u));
            asm("fma.rn.bf16x2 %0,%1,%3,%2;":"=r"(q.z):"r"(a.z),"r"(b.z),"r"(0x3f803f80u));
            asm("fma.rn.bf16x2 %0,%1,%3,%2;":"=r"(q.w):"r"(a.w),"r"(b.w),"r"(0x3f803f80u));
            reinterpret_cast<uint4*>(out)[idx]=q;
        }
    }
}
