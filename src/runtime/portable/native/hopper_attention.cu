#define SIZE 128
// Independent numerical and timing probe for the implicit, validated all-ones path.
typedef unsigned U;
typedef unsigned long long Offset;
#define D __device__ __forceinline__
D float e2(float x){float r;asm("ex2.approx.ftz.f32 %0,%1;":"=f"(r):"f"(x));return r;}
D float sig(float x){float r;asm("ex2.approx.f32 %0,%1;":"=f"(r):"f"(-x*1.4426950408889634f));return r;}
D float divp(float a,float b){float r;asm("div.full.f32 %0,%1,%2;":"=f"(r):"f"(a),"f"(b));return r;}
D U pack(float a,float b){U z;asm("cvt.rn.bf16x2.f32 %0,%2,%1;":"=r"(z):"f"(a),"f"(b));return z;}
D float bf(U x,int j){return __uint_as_float(j?(x&0xffff0000u):(x<<16));}
D void dot(float *c,const U *a,const U *b){
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        :"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
}
D U sw(int r,int d){return r*16+(d^((((r>>1)&3)^((r>>3)&1))<<2));}
D float redmax(float a){
    a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,2));return fmaxf(a,__shfl_xor_sync(0xffffffff,a,1));
}
D float redsum(float a){
    a=__fadd_rn(a,__shfl_xor_sync(0xffffffff,a,1));return __fadd_rn(a,__shfl_xor_sync(0xffffffff,a,2));
}

D void blockcopy(U ad,const U *src){
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n\t"
        "cp.async.cg.shared.global [%0+1024], [%1+65536], 16;\n\t"
        "cp.async.cg.shared.global [%0+2048], [%1+131072],16;\n\t"
        "cp.async.cg.shared.global [%0+3072], [%1+196608],16;\n\t"
        "cp.async.commit_group;\n\t"::"r"(ad),"l"(src):"memory");
}
D void tailcopy(U ad,const U *x,U n,U tile,U tx){
    #pragma unroll
    for(U j=0;j<4;j++){
        U t=tx/8+16*j+64*tile;
        const U *p=x+(t<n?t:0)*1024+(tx%8)*4;
        asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"::"r"(ad+j*1024),"l"(p),"r"(t<n?16:0):"memory");
    }
    asm volatile("cp.async.commit_group;":::"memory");
}
D void read4(U *b, U ptr){
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(b[0]),"=r"(b[1]),"=r"(b[2]),"=r"(b[3]):"r"(ptr));
}
// Feed packed BF16 bias and KV in the same commit group. Exactly eight
// aligned sectors per thread. The KV producer below owns commit_group.
D void stage20(U dst,const U *src){
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n\t"
        "cp.async.cg.shared.global [%0+512], [%1+512], 16;\n\t"
        "cp.async.cg.shared.global [%0+1024], [%1+1024], 16;\n\t"
        "cp.async.cg.shared.global [%0+1536], [%1+1536], 16;\n\t"
        ::"r"(dst),"l"(src):"memory");
}
D void words20(U *w,U src){
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3},[%4];"
        :"=r"(w[0]),"=r"(w[1]),"=r"(w[2]),"=r"(w[3]):"r"(src):"memory");
}
D void keys20(U *b,U ptr){
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
        :"=r"(b[0]),"=r"(b[1]),"=r"(b[2]),"=r"(b[3]):"r"(ptr));
}

D void kv12(U addr,const U *x,U row,U tid,int n){
    #pragma unroll
    for(U j=0;j<4;++j){
        U t=tid/8+16*j+row;
        const U *p=x+(t<n?t:0)*1024+(tid%8)*4;
        U dest=addr+((tid&4)?((j&1)*512+(j&2)*1024):j*1024);
        asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"::"r"(dest),"l"(p),"r"(t<n?16:0):"memory");
    }
    asm volatile("cp.async.commit_group;":::"memory");
}
D void fullkv(U addr,const U *x,U tid){
    #pragma unroll
    for(U j=0;j<4;++j){
        const U step=(tid&4)?((j&1)*512+(j&2)*1024):j*1024;
        asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(addr+step),"l"(x+j*16384):"memory");
    }
    asm volatile("cp.async.commit_group;":::"memory");
}
D void m64(float *z,const U *q,unsigned long long b){
    asm volatile("{ .reg .pred p; setp.ne.b32 p,1,0; "
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0; }"
    :"+f"(z[0]),"+f"(z[1]),"+f"(z[2]),"+f"(z[3]),"+f"(z[4]),"+f"(z[5]),"+f"(z[6]),"+f"(z[7]),"+f"(z[8]),"+f"(z[9]),"+f"(z[10]),"+f"(z[11]),"+f"(z[12]),"+f"(z[13]),"+f"(z[14]),"+f"(z[15]),"+f"(z[16]),"+f"(z[17]),"+f"(z[18]),"+f"(z[19]),"+f"(z[20]),"+f"(z[21]),"+f"(z[22]),"+f"(z[23]),"+f"(z[24]),"+f"(z[25]),"+f"(z[26]),"+f"(z[27]),"+f"(z[28]),"+f"(z[29]),"+f"(z[30]),"+f"(z[31]):"r"(q[0]),"r"(q[1]),"r"(q[2]),"r"(q[3]),"l"(b):"memory");
}

D void pv(float *z,const U *q,unsigned long long b){
    asm volatile("{ .reg .pred p; setp.ne.b32 p,1,0; "
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 1; }"
    :"+f"(z[0]),"+f"(z[1]),"+f"(z[2]),"+f"(z[3]),"+f"(z[4]),"+f"(z[5]),"+f"(z[6]),"+f"(z[7]),"+f"(z[8]),"+f"(z[9]),"+f"(z[10]),"+f"(z[11]),"+f"(z[12]),"+f"(z[13]),"+f"(z[14]),"+f"(z[15]):"r"(q[0]),"r"(q[1]),"r"(q[2]),"r"(q[3]),"l"(b):"memory");
}
extern "C" __global__ __launch_bounds__(SIZE,5) void natural_k(const U *__restrict__ mat, const U *__restrict__ bias,U *__restrict__ out,int n,int nt,double scale64){
    const float scale=float(scale64);
    __shared__ __align__(1024) U sm[4][2048];
    const U l=threadIdx.x%32,wa=threadIdx.x/32,m=blockIdx.x*(SIZE/2)+wa*16+(l>>2),a=l%4;
    const U h=blockIdx.z*4+(blockIdx.y%4),r=blockIdx.y/4;
    const U *x=mat+Offset(r)*n*1024+h*64;
    const U *base=bias+(h*nt+min(int(m/64),nt-1))*nt*2048+(wa%4)*512+l*4;
    {
    U q[8];float acc[16]={};
    float den[2]={};
    const U tid=threadIdx.x,part=tid/8;
    const U pr=(part&~14)|((part&2)<<2)|((part&12)>>1);
    const U dest=(tid/4%2)*1024+((tid&4)?((part&1)|((part&2)<<3)|((part&28)>>1)):pr)*16+((tid%4)^((pr>>1)&3))*4;
    const U *start=x+part*1024+(tid%8)*4;
    const U ad=__cvta_generic_to_shared(&sm[0][0]);
    const U bd=ad+16384+wa*2048+l*16;
    stage20(bd,base);
    fullkv(ad+dest*4,start,tid);
    #pragma unroll
    for(int j=0;j<8;j++){int t=m+(j%2)*8;q[j]=x[(t<n?t:0)*1024+32+4*(j/2)+a];}
    const U kr=sw(l%8,4*(l/8))*4;
    const U vr=sw((l&1)+((l&14)<<1),(l/16)*4)*4;
    #pragma unroll 1
    for(int tile=0;tile<nt;tile++){
        // One barrier: at entry the previous iteration is done reading
        // slot (tile+1)%2, and this thread has drained its current copies.
        asm volatile("cp.async.wait_group 0;":::"memory");
        __syncthreads();
        const U page=(tile&1)*8192;
        const U curr=ad+page;
        if(tile+1<nt){
            const U other=page^8192;
            const U next=ad+other+4*dest;
            stage20(bd+other,base+(tile+1)*2048);
            if(tile+2<nt)fullkv(next,start+(tile+1)*65536,tid);
            else kv12(next,x,(tile+1)*64,tid,n);
        }
        // Each 16-key PV update consumes only two m16n8 QK fragments.
        // Reorder independent chains, never the additions within a chain.
        float allQ[32]={};
        asm volatile("wgmma.fence.sync.aligned;" :::"memory");
        #pragma unroll
        for(U v=0;v<8;v+=8){
            unsigned long long d=(2ull<<62)|(32ull<<32)|(1ull<<16)|((curr+v*512)>>4);
            m64(allQ+4*v,q,d);
            m64(allQ+4*v,q+4,d+2);
        }
        asm volatile("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;" :::"memory");
        float sum20[2][4];U pm[4][4];
        #pragma unroll
        for(int u=0;u<2;++u){
            U w[2][4];
            #pragma unroll
            for(int j=0;j<2;++j)words20(w[j],bd+page+(2*u+j)*512);
            #pragma unroll
            for(int k=0;k<2;++k){
                U *p=pm[u*2+k];
                #pragma unroll
                for(int j=0;j<2;++j){
                    const int f=4*u+2*j+k;
                    const float *score=allQ+f*4;
                    #pragma unroll
                    for(int y=0;y<2;++y){
                        float prob[2];
                        #pragma unroll
                        for(int a20=0;a20<2;++a20){
                            const int s=2*k+a20;
                            const float beta=bf(w[j][2*k+y],a20)*1.4426950408889634f;
                            const float val=e2(__fmaf_rn(score[2*y+a20],scale,beta));
                            prob[a20]=val;
                            sum20[y][s]=(u==0 && j==0)?val:__fadd_rn(sum20[y][s],val);
                        }
                        p[2*j+y]=pack(prob[0],prob[1]);
                    }
                }
            }
        }
        asm volatile("wgmma.fence.sync.aligned;" :::"memory");
        #pragma unroll
        for(U v=0;v<4;v++){
            unsigned long long d=(2ull<<62)|(32ull<<32)|(1ull<<16)|((curr+4096+v*1024)>>4);
            pv(acc,pm[v],d);
        }
        asm volatile("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;" :::"memory");
        #pragma unroll
        for(int y=0;y<2;++y){
            const float mass=__fadd_rn(__fadd_rn(sum20[y][0],sum20[y][1]),
                                      __fadd_rn(sum20[y][2],sum20[y][3]));
            den[y]=__fadd_rn(den[y],mass);
        }
    }
    asm volatile("cp.async.wait_group 0;":::"memory");
    bool bad=false;
    #pragma unroll
    for(int y=0;y<2;y++) {
        float mass=redsum(den[y]);
        den[y]=mass;
        bool safe=(mass>=0x1p-32f && mass<=0x1p40f);
        #pragma unroll
        for(int i=0;i<8;i++){
            const float a=acc[4*(i/2)+2*y+(i&1)];
            safe=safe && (fabsf(a)<=mass*0x1p32f);
        }
        if(m+8*y<n && !safe) bad=true;
    }
    const int repeat=__syncthreads_or(bad);
    if(!repeat){
    #pragma unroll
    for(int y=0;y<2;y++){
        const U t=m+8*y;
        if(t<n){
            #pragma unroll
            for(int i=0;i<4;i++){
                int d=i*4+a;U g=x[t*1024+48+d];
                U o=pack(divp(acc[i*4+2*y],den[y]),divp(acc[i*4+2*y+1],den[y]));
                U gi=pack(divp(1.f,1.f+sig(bf(g,0))),divp(1.f,1.f+sig(bf(g,1))));
                out[(Offset(r)*n+t)*256+h*16+d]=pack(bf(o,0)*bf(gi,0),bf(o,1)*bf(gi,1));
            }
        }
    }
    return;
    }
    }
    U q[8];float acc[16]={};float old[2]={-__int_as_float(0x7f800000),-__int_as_float(0x7f800000)},den[2]={};

    const U tid=threadIdx.x,part=tid/8;
    const U dest=(tid&4)?(1024+sw(part,(tid%4)*4)):sw((part&~14)|((part&2)<<2)|((part&12)>>1),(tid%4)*4);
    const U *start=x+part*1024+(tid%8)*4;
    const U ad=__cvta_generic_to_shared(&sm[0][0]);
    blockcopy(ad+dest*4,start);
    #pragma unroll
    for(int j=0;j<8;j++){int t=m+(j%2)*8;q[j]=x[(t<n?t:0)*1024+32+4*(j/2)+a];}
    const U kr=sw(l%8,4*(l/8))*4;
    const U vr=sw((l&1)+((l&14)<<1),(l/16)*4)*4;
    #pragma unroll 1
    for(int tile=0;tile<nt;tile++){
        U curr=ad+(tile&1)*8192, next=ad+((tile+1)&1)*8192+4*dest;
        if(tile+2<nt)blockcopy(next,start+(tile+1)*65536);
        else tailcopy(next,x,n,tile+1,tid);
        uint4 tmp[4];
        #pragma unroll
        for(int j=0;j<4;j++)tmp[j]=reinterpret_cast<const uint4*>(base+tile*2048)[32*j];
        asm volatile("cp.async.wait_group 1;":::"memory");__syncthreads();
        float z[32]={};
        #pragma unroll
        for(int u=0;u<8;u++){
            U b[4];
            const U ptr=curr+(kr^((u&1)*16))+u*512;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];":"=r"(b[0]),"=r"(b[1]),"=r"(b[2]),"=r"(b[3]):"r"(ptr));
            dot(z+u*4,q,b);dot(z+u*4,q+4,b+2);
        }
        #pragma unroll
        for(int y=0;y<2;y++){
            float mx=old[y];float local[4]={mx,mx,mx,mx};
            #pragma unroll
            for(int i=0;i<16;i++){
                int e=4*(i/2)+2*y+(i&1);
                float b=bf(reinterpret_cast<U*>(tmp)[e/2],i&1)*1.4426950408889634f;
                z[e]=__fmaf_rn(z[e],scale,b);
                local[i%4]=i<4?z[e]:fmaxf(local[i%4],z[e]);
            }
            mx=fmaxf(old[y],redmax(fmaxf(fmaxf(local[0],local[1]),fmaxf(local[2],local[3]))));
            float factor=e2(old[y]-mx);old[y]=mx;
            float sums[4]={};
            #pragma unroll
            for(int i=0;i<16;i++){
                int e=4*(i/2)+2*y+(i&1);z[e]=e2(z[e]-mx);sums[i%4]=i<4?z[e]:__fadd_rn(sums[i%4],z[e]);
            }
            const float total=__fadd_rn(__fadd_rn(sums[0],sums[1]),__fadd_rn(sums[2],sums[3]));
            den[y]=__fmaf_rn(den[y],factor,redsum(total));
            #pragma unroll
            for(int i=0;i<8;i++)acc[4*(i/2)+2*y+(i&1)]*=factor;
        }
        #pragma unroll
        for(int u=0;u<2;u++){
            U p[2][4];
            #pragma unroll
            for(int j=0;j<4;j++){
                const int b=16*u+8*(j/2)+2*(j%2);
                const U lo=pack(z[b],z[b+1]),hi=pack(z[b+4],z[b+5]);
                p[0][j]=lo;
                p[1][j]=hi;
            }
            #pragma unroll
            for(int k=0;k<2;k++){
                #pragma unroll
                for(int d=0;d<2;d++){
                    U b[4];
                    read4(b,curr+4096+u*2048+k*128+(vr^(k*16+d*32)));
                    dot(acc+d*8,p[k],b);
                    dot(acc+d*8+4,p[k],b+2);
                }
            }
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_group 0;":::"memory");
    #pragma unroll
    for(int y=0;y<2;y++){
        const U t=m+8*y;
        if(t<n){
            #pragma unroll
            for(int i=0;i<4;i++){
                int d=i*4+a;U g=x[t*1024+48+d];
                U o=pack(divp(acc[i*4+2*y],den[y]),divp(acc[i*4+2*y+1],den[y]));
                U gi=pack(divp(1.f,1.f+sig(bf(g,0))),divp(1.f,1.f+sig(bf(g,1))));
                out[(Offset(r)*n+t)*256+h*16+d]=pack(bf(o,0)*bf(gi,0),bf(o,1)*bf(gi,1));
            }
        }
    }
}
