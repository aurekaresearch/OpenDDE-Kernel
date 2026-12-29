// TM W8A8 screen. Derived from the local PT25 four-stage K=512 pipeline.
// 128 threads, 65536 bytes opt-in, grid (64,ceil(pitch*pitch/512),1).
// x[n*n,512], w[2048,512] int8 interleaved (A_p,A_g) then (B_p,B_g).
// sx[n*n], sw[2048] float. h[1024,pitch,pitch] BF16 includes +0 padding.
// Host checks implicit ones, 64 <= n <= 1598, pitch=ceil(n/16)*16.
// Address arithmetic in BF16 elements is unsigned. No direction-dependent write.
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

extern "C" __global__ __launch_bounds__(128,2)
void tm115(const I8* __restrict__ x,const I8* __restrict__ w,
          const float* __restrict__ sx,const float* __restrict__ sw,
          unsigned short* __restrict__ h,int n0,int pitch0){
    extern __shared__ __align__(16) U ring25[];
    const U base=__cvta_generic_to_shared(ring25);
    const U t=threadIdx.x,warp=t/32,l=t&31;
    const U first=(blockIdx.y*4+(blockIdx.x&3))*128;
    const U n=U(n0),pitch=U(pitch0),plane=pitch*pitch;
    if(first>=plane)return;
    const U i0=first/pitch,j0=first-i0*pitch;
    U rows[4];
    #pragma unroll
    for(U k=0;k<4;k++){
        const U offset=t/4+k*32;
        rows[k]=source115(i0,j0+offset,n,pitch);
    }
    const U col=128*(blockIdx.x/4);
    const I8* tileW=w+col*512;
    #pragma unroll
    for(U st=0;st<3;st++)feed25(base,st,x,tileW,rows,t);
    int acc[4][8][4]={};
    const U mr=(warp>>1)*64,nc=(warp&1)*64;
    const U ar=mr+(l&15);
    // B fragment order: 8 columns x Klo, same 8 x Khi, next 8 x Klo/Khi.
    const U br=nc+(l&7)+(l/16)*8;
    const U ax=vec25(ar,l/16)*16;
    const U bw=8192+vec25(br,(l/8)&1)*16;
    #pragma unroll
    for(U st=0;st<8;++st){
        if(st<6)asm volatile("cp.async.wait_group 2;":::"memory");
        else if(st==6)asm volatile("cp.async.wait_group 1;":::"memory");
        else asm volatile("cp.async.wait_group 0;":::"memory");
        __syncthreads();
        if(st<5)feed25(base,st+3,x,tileW,rows,t);
        const U page=base+(st&3)*16384;
        #pragma unroll
        for(U half=0;half<2;half++){
            U a[4][4],b[4][4];
            #pragma unroll
            for(U i=0;i<4;i++){
                read25(a[i],page+(ax^(half*32))+i*1024);
                read25(b[i],page+(bw^(half*32))+i*1024);
            }
            #pragma unroll
            for(U i=0;i<4;i++){
                #pragma unroll
                for(U j=0;j<8;j++){
                    const U k=(i&1)?7-j:j;
                    mma25(acc[i][k],a[i],b[k/2]+2*(k&1));
                }
            }
        }
    }
    // The last wait drained all groups. Retire the shared operands before the relay.
    __syncthreads();
    float2 scales[8];
    #pragma unroll
    for(U j=0;j<8;j++)
        scales[j]=reinterpret_cast<const float2*>(sw)[(col+nc)/2+j*4+(l&3)];
    U* relay=ring25+warp*1024;
    const U local=mr+l/4;
    #pragma unroll
    for(U y=0;y<8;y++){
        const U row=local+8*y;
        const float xs=sx[source115(i0,j0+row,n,pitch)];
        #pragma unroll
        for(U j=0;j<4;j++){
            const float v0=pg115(acc[y/2][2*j]+2*(y&1),xs,scales[2*j]);
            const float v1=pg115(acc[y/2][2*j+1]+2*(y&1),xs,scales[2*j+1]);
            relay[relay115(row-mr,j*4+(l&3))]=pair25(v0,v1);
        }
    }
    __syncwarp(0xffffffffu);
    const U row8=(l&7)*8;
    const U pos=first+mr+row8;
    // Each CTA completely owns a 128-row physical interval. A vector
    // never crosses a pitch boundary because pitch is a multiple of 16.
    const U j=column115(j0+mr+row8,pitch);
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
}
