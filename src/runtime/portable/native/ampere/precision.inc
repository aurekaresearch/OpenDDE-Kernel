// Called after the common row and padded-index checks. The full protocol
// keeps both initial passes on the original attention and TM output path.
// Each seed starts its own schedule. CP retains its own schedule.
    static constexpr unsigned base_passes=2;
    bool mixed_enabled=false;
    U117 borrowed_input=0;
    U117 bound_weights[48][2][2]{};
    unsigned mixed_outputs=0, mixed_attention=0;

    bool mixed_round() const {
        return mixed_enabled && recycle36::iteration(blocks23)>=base_passes;
    }

    void configure_mixed(std::string_view arm){
#ifndef COMPACT22
        // configure23 has opened the communicator. Program::localize
        // runs later, so the plan still reports one rank at this point.
        // Switching the stopping policy must not change the arithmetic
        // of full-width attention or the projection schedule.
        if(arm!="all5" || cp.active())return;
        ensure(mode117==5 && recycle36::first()==480 && recycle36::blocks()==960,
               "full recycle schedule");
        register23(244,"dual",dual64_image,sizeof(dual64_image),dual64_sha,
                   {{0,8},{8,8},{16,8},{24,8},{32,8},{40,8},{48,8},{56,8},{64,8},{72,8},{80,4}});
        cu(cuFuncSetAttribute(functions.at(244),CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,49152));
        register23(245,"natural_bias",log_bias_image,sizeof(log_bias_image),log_bias_sha,
                   {{0,8},{8,8},{16,4},{20,4}});
        register23(246,"natural_k",mixed_image,sizeof(mixed_image),mixed_sha,
                   {{0,8},{8,8},{16,8},{24,4},{28,4},{32,8},{40,8}});
        // Weight rows and FP32 scales for two projections per direction.
        stride117+=2048ull*516;
        std::fprintf(stdout,"MIXED_HASHES %s %s %s\n",dual64_sha,log_bias_sha,mixed_sha);
        mixed_enabled=true;
#else
        (void)arm;
#endif
    }

    void verify_mixed(){
        const auto expected=mixed_enabled ? (blocks23-2*base_passes*48)*2 : 0u;
        ensure(!borrowed_input && mixed_attention+(mixed_enabled?short375:0u)==expected && mixed_outputs==expected,
               "mixed projection and attention coverage");
        std::fprintf(stdout,"MIXED_FULL %u %u %u\n",mixed_outputs,mixed_attention,blocks23*2-mixed_attention);
    }

    template<class S> bool mixed_residual(unsigned layer,unsigned index,const S& step){
        if(step.name!="tm.out.residual" && step.name!="tm.in.residual")return false;
        unsigned dir=step.name=="tm.in.residual";
        auto& v=step.args;
        unsigned rows=length23*length23;
        ensure(v.size()==9 && v.at(6).bits==rows && index==dir+1 && borrowed_input && v.at(1).bits==borrowed_input &&
            !v.at(7).bits && !v.at(8).bits && layer<48 && dir==mixed_outputs%2,"mixed ordering");
        U117 z=v.at(2).bits,out=v.at(5).bits;
        U117 in=temp117,si=in+512ull*rows,post=borrowed_input,sp=post+512ull*rows;
        U117 wo=cache117+256+layer*stride117+(12288ull+1024ull*dir)*516,so=wo+512*512;
        U117 wg=wo+512*516,sg=wg+512*512;
        ensure(sg+512*4<=cache117+cacheBytes117 && si+4ull*rows<=temp117+tempBytes117,"mixed capacity");
        cu(cuMemsetD32Async(cache117,0,1,nullptr));
        for(unsigned b=0;b<2;++b){
            auto& p=bound_weights[layer][dir][b];
            if(!p){
                ensure(blocks23/48==base_passes,"mixed setup");
                p=v.at(3+b).bits;quant117(p,b?wg:wo,b?sg:so,512);
            }
            ensure(p && p==v.at(3+b).bits,"mixed stale");
        }
        // The quantized input in temp117 supersedes the private BF16 xin.
        // Its last original consumer was the first projection. Reuse its
        // first 516 bytes per logical row until this residual completes.
        const U117 plane=U117(rows)*1024;
        auto split=[&](U117 x,U117 bytes) {
            return x && (x<post ? post-x>=bytes : x-post>=plane);
        };
        ensure(post && !(post%16) && sp+4ull*rows<=post+plane &&
            split(z,plane) && split(out,plane) && split(v.at(0).bits,plane)
            && split(in,tempBytes117) && split(cache117,cacheBytes117),"mixed overlap");
        quant117(v.at(0).bits,post,sp,rows);
        unsigned invalid=0;
        cu(cuMemcpyDtoH(&invalid,cache117,sizeof(invalid)));
        ensure(!invalid,"mixed activation");
        constexpr unsigned band=65535u*64u;
        for(unsigned first=0;first<rows;first+=band){
            unsigned part=std::min(band,rows-first);
            const U117 offset=first;
            U117 po=post+offset*512,pi=in+offset*512,ps=sp+offset*4,is=si+offset*4;
            U117 zi=z+offset*1024,zo=out+offset*1024;
            void* args[]={&po,&pi,&ps,&is,&wo,&wg,&so,&sg,&zi,&zo,&part};
            cu(cuLaunchKernel(functions.at(244),8,(part+63)/64,1,128,1,1,49152,nullptr,args,nullptr));
        }
        borrowed_input=0;++mixed_outputs;return true;
    }
