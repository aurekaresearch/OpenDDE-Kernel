// Hopper SM90a signed INT8 projections. Compile one entry per image.
// Launch one warpgroup per 128 x 128 tile with 64 KiB of dynamic shared memory.
// X and weights have K=512. Row and column scales are applied separately in
// FP32, with the same rounding and final BF16 conversion as the base kernels.
#if !defined(__CUDA_ARCH_FEAT_SM90_ALL)
#error "These projections require the SM90a compiler target"
#endif
#if defined(BUILD_tm115) + defined(BUILD_pt25) + defined(BUILD_mm115_512) != 1
#error "Select exactly one projection"
#endif

using U = unsigned;
using I8 = signed char;
#define PD __device__ __forceinline__

// Rotate 16-byte vectors: contiguous 8-row ldmatrix groups hit all 32 banks.
PD U vec25(U row,U vec) { return row*4+(vec^((row>>1)&3)); }
PD void copy25(U dst,const I8* ptr){
    asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(dst),"l"(ptr):"memory");
}
// Base position is a multiple of 128. At most two row boundaries
// (pitch >= 64); use the compact n*n input, never the padding in xin.
PD U column115(U j,U pitch) {
    j=(j>=pitch)?j-pitch:j;
    return (j>=pitch)?j-pitch:j;
}
PD U source115(U i,U j,U n,U pitch) {
    i+=U(j>=pitch)+U(j>=pitch*2);
    j=column115(j,pitch);
    return i<n && j<n ? i*n+j : 0;
}
PD void feed25(U arena,U page,const I8* x,const I8* w,const U (&rows)[4],U tid){
    const U dest=arena+(page&3)*16384;
    const U v=tid&3;
    #pragma unroll
    for(U i=0;i<4;i++){
        const U r=tid/4+i*32;
        const U offset=page*64+v*16;
        const U line=dest+vec25(r,v)*16;
        // Inactive rows use one in-bounds row and never publish their accumulator.
        copy25(line,x+rows[i]*512+offset);
        copy25(line+8192,w+r*512+offset);
    }
    asm volatile("cp.async.commit_group;":::"memory");
}

// Both operands have a 64-byte swizzle. Each page begins on a swizzle
// boundary. The next eight rows start 512 bytes (32 descriptor units) later.
using U64=unsigned long long;
PD U64 desc90(U addr){
 return (U64(2)<<62)|(U64(32)<<32)|(U64(1)<<16)|(addr>>4);
}
PD void update90(int (&c)[16][4],U64 a,U64 b){
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p,1,0; "
        "wgmma.mma_async.sync.aligned.m64n128k32.s32.s8.s8 {"
        "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63"
        "}, %64, %65, p; }"
        : "+r"(c[0][0]), "+r"(c[0][1]), "+r"(c[0][2]), "+r"(c[0][3]),
          "+r"(c[1][0]), "+r"(c[1][1]), "+r"(c[1][2]), "+r"(c[1][3]),
          "+r"(c[2][0]), "+r"(c[2][1]), "+r"(c[2][2]), "+r"(c[2][3]),
          "+r"(c[3][0]), "+r"(c[3][1]), "+r"(c[3][2]), "+r"(c[3][3]),
          "+r"(c[4][0]), "+r"(c[4][1]), "+r"(c[4][2]), "+r"(c[4][3]),
          "+r"(c[5][0]), "+r"(c[5][1]), "+r"(c[5][2]), "+r"(c[5][3]),
          "+r"(c[6][0]), "+r"(c[6][1]), "+r"(c[6][2]), "+r"(c[6][3]),
          "+r"(c[7][0]), "+r"(c[7][1]), "+r"(c[7][2]), "+r"(c[7][3]),
          "+r"(c[8][0]), "+r"(c[8][1]), "+r"(c[8][2]), "+r"(c[8][3]),
          "+r"(c[9][0]), "+r"(c[9][1]), "+r"(c[9][2]), "+r"(c[9][3]),
          "+r"(c[10][0]), "+r"(c[10][1]), "+r"(c[10][2]), "+r"(c[10][3]),
          "+r"(c[11][0]), "+r"(c[11][1]), "+r"(c[11][2]), "+r"(c[11][3]),
          "+r"(c[12][0]), "+r"(c[12][1]), "+r"(c[12][2]), "+r"(c[12][3]),
          "+r"(c[13][0]), "+r"(c[13][1]), "+r"(c[13][2]), "+r"(c[13][3]),
          "+r"(c[14][0]), "+r"(c[14][1]), "+r"(c[14][2]), "+r"(c[14][3]),
          "+r"(c[15][0]), "+r"(c[15][1]), "+r"(c[15][2]), "+r"(c[15][3])
        : "l"(a), "l"(b) : "memory");
}
PD U pair25(float lo,float hi){
    U v;asm("cvt.rn.bf16x2.f32 %0,%2,%1;":"=r"(v):"f"(lo),"f"(hi));return v;
}
PD float unscale25(int a,float x,float w){
    // As specified: do not form x*w first (underflow), and do not fold these.
    return __fmul_rn(__fmul_rn(__int2float_rn(a),x),w);
}

#if defined(BUILD_tm115)
PD float pg115(const int* c,float x,float2 s){
    const float p=unscale25(c[0],x,s.x);
    const float g=unscale25(c[1],x,s.y);
    float e,gate;
    asm("ex2.approx.ftz.f32 %0,%1;":"=f"(e):"f"(-g*1.4426950408889634f));
    asm("div.full.f32 %0,%1,%2;":"=f"(gate):"f"(1.f),"f"(__fadd_rn(1.f,e)));
    return __fmul_rn(gate,p);
}
// Pair c contains channels (8*(c/4)+c%4) and (+4). A vector read
// gets four successive rows. Each 8-lane group covers 32 banks.
PD U relay115(U row,U c){
    return c*64+(row&4)*8+((row/8^(row&4)^(c&3))*4)+(row&3);
}
PD uint4 vectors115(uint4 a,uint4 b,U selector){
    return make_uint4(__byte_perm(a.x,a.y,selector),__byte_perm(a.z,a.w,selector),
                      __byte_perm(b.x,b.y,selector),__byte_perm(b.z,b.w,selector));
}

#elif defined(BUILD_pt25)
PD float swiglu25(const int* c,float x,float2 s){
    const U ab=pair25(unscale25(c[0],x,s.x),unscale25(c[1],x,s.y));
    const float a=__uint_as_float(ab<<16), b=__uint_as_float(ab&0xffff0000u);
    float e,u;
    asm("ex2.approx.ftz.f32 %0,%1;":"=f"(e):"f"(-a*1.4426950408889634f));
    asm("div.full.f32 %0,%1,%2;":"=f"(u):"f"(a),"f"(__fadd_rn(1.f,e)));
    const U rounded=pair25(u,0.f);
    return __fmul_rn(__uint_as_float(rounded<<16),b);
}
PD U relay25(U row,U group){return row*16+4*(group^((row>>1)&3));}

#endif

// Each warp owns two 16-row strips, covering 128 columns. Treat each
// 16 x 128 strip as two 16 x 64 subtiles for the original epilogues.
PD U row90(U warp, U y) {return 16*warp + 64*(y/4) + 8*(y&1);}
PD U col90(U y) {return 64*((y/2)&1);}

extern "C" __global__ __launch_bounds__(128,2)
#if defined(BUILD_tm115)
void tm115(const I8* __restrict__ x,const I8* __restrict__ w,
          const float* __restrict__ sx,const float* __restrict__ sw,
          unsigned short* __restrict__ h,int n0,int pitch0){
#elif defined(BUILD_pt25)
void pt25(const I8* __restrict__ x,const I8* __restrict__ w,
          const float* __restrict__ sx,const float* __restrict__ sw,
          unsigned short* __restrict__ h,int rows){
#else
void mm115_512(const I8* __restrict__ x,const I8* __restrict__ w,
          const float* __restrict__ sx,const float* __restrict__ sw,
          unsigned short* __restrict__ h,int rows){
#endif
    extern __shared__ __align__(16) U ring25[];
    const U base=__cvta_generic_to_shared(ring25);
    const U t=threadIdx.x,warp=t/32,l=t&31;
    const U first=(blockIdx.y*4+(blockIdx.x&3))*128;
#if defined(BUILD_tm115)
    const U n=U(n0),pitch=U(pitch0),plane=pitch*pitch;
    if(first>=plane)return;
    const U i0=first/pitch,j0=first-i0*pitch;
    U source_rows[4];
    #pragma unroll
    for(U k=0;k<4;k++){
        const U offset=t/4+k*32;
        source_rows[k]=source115(i0,j0+offset,n,pitch);
    }
#else
    if(first>=U(rows))return;
    const U left=U(rows)-first;
    U source_rows[4];
    #pragma unroll
    for(U k=0;k<4;k++){
        const U offset=t/4+k*32;
        source_rows[k]=first+(offset<left?offset:0);
    }
#endif
    // At stage s the producer loads s+2, reusing slot s-2. The previous
    // wait_group 1 retired WGMMA through s-2 for this whole warpgroup.
    // The CTA barrier also makes the completed copies for s visible.
    // On the last stage, drain both engines before using the relay.
    const U col=128*(blockIdx.x/4);
    const I8* tileW=w+col*512;
    #pragma unroll
    for(U st=0;st<2;st++)feed25(base,st,x,tileW,source_rows,t);
    int acc[2][16][4]={};
    asm volatile("wgmma.fence.sync.aligned;":::"memory");
    #pragma unroll
    for(U st=0;st<8;++st){
        if(st<7)asm volatile("cp.async.wait_group 1;":::"memory");
        else asm volatile("cp.async.wait_group 0;":::"memory");
        __syncthreads();
        if(st<6)feed25(base,st+2,x,tileW,source_rows,t);
        const U page=base+(st&3)*16384;
        #pragma unroll
        for(U half=0;half<2;half++){
            U64 b=desc90(page+8192+32*half);
            update90(acc[0],desc90(page+32*half),b);
            update90(acc[1],desc90(page+4096+32*half),b);
        }
        asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
        if(st<7)asm volatile("wgmma.wait_group.sync.aligned 1;":::"memory");
        else asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
    }
    __syncthreads();
    float2 scales[16];
    #pragma unroll
    for(U j=0;j<16;j++)
        scales[j]=reinterpret_cast<const float2*>(sw)[col/2+j*4+(l&3)];
#if defined(BUILD_tm115)
    U* relay=ring25+warp*1024;
    #pragma unroll
    for(U y=0;y<8;y++){
        const U row=row90(warp,y)+l/4, nc=col90(y);
        const float xs=sx[source115(i0,j0+row,n,pitch)];
        #pragma unroll
        for(U j=0;j<4;j++){
            const float v0=pg115(acc[y/4][nc/8+2*j]+2*(y&1),xs,scales[nc/8+2*j]);
            const float v1=pg115(acc[y/4][nc/8+2*j+1]+2*(y&1),xs,scales[nc/8+2*j+1]);
            relay[relay115(l/4+8*y,j*4+(l&3))]=pair25(v0,v1);
        }
    }
    __syncwarp(0xffffffffu);
    const U row8=(l&7)*8;
    const U row=row90(warp,row8/8), nc=col90(row8/8);
    const U pos=first+row;
    // Each CTA completely owns a 128-row physical interval. A vector
    // never crosses a pitch boundary because pitch is a multiple of 16.
    const U j=column115(j0+row,pitch);
    const U remain=(pos<n*pitch && j<n)?min(8u,n-j):0;
    const U mask0=remain>=2?~0u:(remain==1?65535u:0u);
    const U mask1=remain>=4?~0u:(remain==3?65535u:0u);
    const U mask2=remain>=6?~0u:(remain==5?65535u:0u);
    const U mask3=remain>=8?~0u:(remain==7?65535u:0u);
    #pragma unroll
    for(U k=0;k<4;k++){
        const U c=k*4+l/8;
        const uint4 a=*reinterpret_cast<const uint4*>(relay+relay115(row8,c));
        const uint4 b=*reinterpret_cast<const uint4*>(relay+relay115(row8+4,c));
        #pragma unroll
        for(U high=0;high<2;high++){
            const U ch=(col+nc)/2+k*8+l/8+4*high;
            const uint4 v=vectors115(a,b,high?0x7632u:0x5410u);
            const uint4 z=make_uint4(v.x&mask0,v.y&mask1,v.z&mask2,v.w&mask3);
            *reinterpret_cast<uint4*>(h+(ch*plane+pos))=z;
        }
    }
#elif defined(BUILD_pt25)
    U* relay=ring25+warp*1024;
    #pragma unroll
    for(U y=0;y<8;y++){
        const U row=row90(warp,y)+l/4, nc=col90(y);
        const float xs=sx[first+(row<left?row:0)];
        #pragma unroll
        for(U j=0;j<4;j++){
            const float v0=swiglu25(acc[y/4][nc/8+2*j]+2*(y&1),xs,scales[nc/8+2*j]);
            const float v1=swiglu25(acc[y/4][nc/8+2*j+1]+2*(y&1),xs,scales[nc/8+2*j+1]);
            relay[relay25(l/4+8*y,j)+(l&3)]=pair25(v0,v1);
        }
    }
    __syncwarp(0xffffffffu);
    #pragma unroll
    for(U y=0;y<8;y++){
        const U row=row90(warp,y)+l/4, nc=col90(y);
        if(row<left){
            const uint4 v=*reinterpret_cast<const uint4*>(relay+relay25(l/4+8*y,l&3));
            const uint4 z=make_uint4(__byte_perm(v.x,v.y,0x5410),__byte_perm(v.z,v.w,0x5410),
                                     __byte_perm(v.x,v.y,0x7632),__byte_perm(v.z,v.w,0x7632));
            const U off=(first+row)*2048+(col+nc)/2+(l&3)*8;
            *reinterpret_cast<uint4*>(h+off)=z;
        }
    }
#else
    // Each warp writes 32 x 128 BF16 values through its own 8 KiB relay.
    U *tile=ring25+2048*warp;
    const U row0=l/4;
    #pragma unroll
    for (U i=0;i<8;i++) {
        const U r=row0+8*i;
        const U src=row90(warp,i)+row0, nc=col90(i);
        const float xs=sx[first+(src<left?src:0)];
        #pragma unroll
        for (U j=0;j<8;j++) {
            const int* c=acc[i/4][nc/8+j]+2*(i&1);
            const U val=pair25(unscale25(c[0],xs,scales[nc/8+j].x),unscale25(c[1],xs,scales[nc/8+j].y));
            tile[32*r+4*(j^row0)+(l&3)]=val;
        }
    }
    __syncwarp(0xffffffffu);
    const unsigned long long columns=static_cast<unsigned long long>(gridDim.x)*32;
    #pragma unroll
    for (U i=0;i<8;i++) {
        const U r=row0+8*i;
        const U src=row90(warp,i)+row0, nc=col90(i);
        if (src<left) {
            #pragma unroll
            for (U half=0;half<2;half++) {
                const U j=4*half+(l&3);
                const uint4 chunk=*reinterpret_cast<const uint4*>(tile+32*r+4*(j^row0));
                const auto idx=(first+src)*columns+col+nc+8*j;
                *reinterpret_cast<uint4*>(h+idx)=chunk;
            }
        }
    }
#endif
}
