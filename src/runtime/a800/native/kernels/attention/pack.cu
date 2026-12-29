extern "C" __global__ void natural_bias(const unsigned short* b, unsigned short* dst,int n,int nt){
    unsigned tid=threadIdx.x, warp=tid/32, lane=tid%32;
    const unsigned h=blockIdx.z, qpage=blockIdx.y, kpage=blockIdx.x;
    unsigned base=((h*nt+qpage)*nt+kpage)*4096+warp*1024+lane*8;
    #pragma unroll
    for(unsigned pair=0;pair<4;++pair){
        unsigned short v[8];
        #pragma unroll
        for(unsigned i=0;i<8;++i){
            unsigned q=qpage*64+warp*16+lane/4+((i&2)?8:0);
            unsigned k=kpage*64+pair*16+(lane%4)*4+((i&4)?2:0)+(i&1);
            v[i]=(q<unsigned(n)&&k<unsigned(n))?b[(h*n+q)*n+k]:0xff80u;
        }
        uint4 z;
        z.x=v[0]|(unsigned(v[1])<<16);z.y=v[2]|(unsigned(v[3])<<16);
        z.z=v[4]|(unsigned(v[5])<<16);z.w=v[6]|(unsigned(v[7])<<16);
        *reinterpret_cast<uint4*>(dst+base+pair*256)=z;
    }
}
