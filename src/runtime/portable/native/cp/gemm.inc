    void submit(const b50b::Gemm& original){
        if(!cp.active() || !mode117){submit_full(original);return;}
        ensure(program->degree()==cp.size(),"CP workspace degree");
        using Axis=ode_cp::Context::Axis;
        auto *dst=reinterpret_cast<void*>(original.c);
        if(original.batch==1){
            ensure(original.m==512 && original.k==2048 && original.ldb==original.k && original.ldc==original.m,"CP transition geometry");
            cp.produce(dst,original.n,2*original.ldc,Axis::Transition,[&](auto part,auto packed){
                auto g=original;
                g.b+=2*packed*g.ldb;
                g.c+=2*part.start*g.ldc;
                g.n=int(part.count);
                submit_full(g);
            });
        }else{
            ensure(original.batch==512 && original.stride_a==original.stride_b && original.stride_b==original.stride_c,"CP triangle geometry");
            cp.produce(dst,original.batch,2*original.stride_c,Axis::Channels,[&](auto part,auto packed){
                auto g=original;
                g.a+=2*packed*g.stride_a;
                g.b+=2*packed*g.stride_b;
                g.c+=2*part.start*g.stride_c;
                g.batch=int(part.count);
                submit_full(g);
            });
        }
    }
