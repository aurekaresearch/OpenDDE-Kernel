        // The source row index is unsigned. Keep each destination launch
        // within signed element offsets, even for a single-device side.
        // These are physical output shards only, not new BMM batches.
        if(cp.active() || (tm && U117(p)*p*1024>UINT32_MAX)){
            ensure(program->degree()==cp.size(),"projection degree");
            if(cp.active())
                ensure(mode117==5 && guarded_tail207 && !full_recycles220 && !recycle36::options(),"CP projection mode");
            using Axis=ode_cp::Context::Axis;
            auto axis=tm?Axis::Channels:pt?Axis::Transition:Axis::Attention;
            auto width=tm?512u:pt?rows:n;
            std::size_t pitch=tm?2ull*p*p:pt?1024ull:1024ull*n;
            ensure(!cp.pending(),"unfinished prior projection");
            const unsigned task_rows=a.rows;
            auto issue=[this,q,wq,s,sw,h,n,p,task_rows,tm,pt](auto band)mutable{
                const auto part=band.local;
                if(!part.count)return;
                const auto packed=band.base/cp.size();
                if(tm){
                    ensure(part.count%64==0 && part.start%64==0 && part.start+part.count<=512 &&
                           task_rows==U117(p)*p && U117(task_rows)*512-1<=UINT32_MAX,
                           "CP projection channels");
                    const unsigned group=U117(part.count)*task_rows-1<=INT32_MAX?part.count:256;
                    ensure(part.count%group==0 && U117(group)*task_rows-1<=INT32_MAX,
                           "projection launch extent");
                    for(unsigned side:{0u,1u})for(unsigned first=0;first<part.count;first+=group){
                        U117 chan=side*512+part.start+first;
                        auto local_w=wq+chan*2*512;
                        auto local_scale=sw+chan*2*4;
                        auto local_h=h+(U117(side)*cp.rows(512).count+packed+first)*2*p*p;
                        void* local[]={&q,&local_w,&s,&local_scale,&local_h,&n,&p};
                        cu(cuLaunchKernel(functions.at(241),group/16,(task_rows+511)/512,1,
                                          128,1,1,65536,nullptr,local,nullptr));
                    }
                }else{
                    auto offset=part.start*(pt?1:n);
                    U117 q0=q+offset*512,s0=s+offset*4,h0=h+packed*(pt?1:n)*4096;
                    unsigned count=unsigned(part.count*(pt?1:n));
                    void* local[]={&q0,&wq,&s0,&sw,&h0,&count,&p};
                    cu(cuLaunchKernel(functions.at(pt?243:242),pt?128:64,(count+511)/512,1,
                                      128,1,1,65536,nullptr,local,nullptr));
                }
            };
            cp.bands(width,pitch,axis,[&](auto band,bool,bool last){
                if(last)cp.reserve(axis,band,[issue,band]()mutable{issue(band);});
                else issue(band);
            });
            ++counts117[j];return;
        }
