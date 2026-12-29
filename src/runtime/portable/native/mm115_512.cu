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
extern "C" __global__ __launch_bounds__(128,2)
void mm115_512(const I8* __restrict__ x,const I8* __restrict__ w,
          const float* __restrict__ sx,const float* __restrict__ sw,
          unsigned short* __restrict__ h,int rows){
    extern __shared__ __align__(16) U ring25[];
    const U base=__cvta_generic_to_shared(ring25);
    const U t=threadIdx.x,warp=t/32,l=t&31;
    const U first=(blockIdx.y*4+(blockIdx.x&3))*128;
    if(first>=U(rows))return;
    const U left=U(rows)-first;
    const U col=128*(blockIdx.x/4);
    const I8* tileW=w+col*512;
    #pragma unroll
    for(U st=0;st<3;st++)feed25(base,st,x,tileW,first,left,t);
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
        if(st<5)feed25(base,st+3,x,tileW,first,left,t);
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
    // Each warp writes [64,64] of row-major BF16 through disjoint 8 KiB.
    U *tile=ring25+2048*warp;
    const U row0=l/4;
    #pragma unroll
    for (U i=0;i<8;i++) {
        const U r=row0+8*i;
        const U src=mr+r;
        const float xs=sx[first+(src<left?src:0)];
        #pragma unroll
        for (U j=0;j<8;j++) {
            const int* c=acc[i/2][j]+2*(i&1);
            const U val=pair25(unscale25(c[0],xs,scales[j].x),unscale25(c[1],xs,scales[j].y));
            tile[32*r+4*(j^row0)+(l&3)]=val;
        }
    }
    __syncwarp(0xffffffffu);
    const unsigned long long columns=static_cast<unsigned long long>(gridDim.x)*32;
    #pragma unroll
    for (U i=0;i<8;i++) {
        const U r=row0+8*i;
        if (mr+r<left) {
            #pragma unroll
            for (U half=0;half<2;half++) {
                const U j=4*half+(l&3);
                const uint4 chunk=*reinterpret_cast<const uint4*>(tile+32*r+4*(j^row0));
                const auto idx=(first+mr+r)*columns+col+nc+8*j;
                *reinterpret_cast<uint4*>(h+idx)=chunk;
            }
        }
    }
}
