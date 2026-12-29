            const auto row_bytes=std::size_t{1024}*p.n;
            const auto both=p;
            cp.produce(reinterpret_cast<void*>(both.out),p.n,row_bytes,ode_cp::Context::Axis::Attention,[&](auto part,auto packed){
                p.mat=both.mat+(program->degree()==1?part.start:packed)*row_bytes*4;
                p.out=both.out+part.start*row_bytes;
                if(active375<16){
                    unsigned mask=recycle36::mask[layer][dir23];
                    ensure(unsigned(std::popcount(mask))==active375,"head identity");
                    void* args_selected[]={&p.mat,&p.tile,&p.out,&p.n,&p.nt,&p.scale,&mask};
                    cu(cuLaunchKernel(functions.at(247),p.nt,part.count*4,4,128,1,1,0,nullptr,args_selected,nullptr));
                }else{
                    cu(cuLaunchKernel(functions.at(231),p.nt,part.count*4,active375/4,128,1,1,0,nullptr,b,nullptr));
                }
            });
