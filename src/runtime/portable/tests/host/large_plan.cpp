#include <cassert>
#include <iostream>
#include <map>
#include <bit>
#include <set>
#include "geometry.hpp"
#include "b115_registry.hpp"
#include "a95_launch.hpp"
const ta50::Image& ta50::image(unsigned i){
    static const Image table[]={
#include "pair_images.inc"
    };
    for(const auto& row:table)if(row.index==i)return row;
    throw std::runtime_error("missing image");
}

static void verify_pg(a84::Invocation v,unsigned n){
    if(v.index!=15 && v.index!=56)return;
    const uint64_t kt=(n+127)/128,p=(n+15)/16*16;
    assert(v.args.size()==9 && v.args[4]==n && v.args[5]==p/8 && v.args[6]==kt);
    assert(v.grid[0]==16 && v.grid[1]<=65535 && v.grid[2]==1);
    if(n*kt<=65535){assert(v.grid[1]==n*kt);return;}
    void* slots[9];
    for(unsigned i=0;i<9;++i)slots[i]=&v.args[i];
    uint64_t done=0;
    auto visit=[&](unsigned y,void** params){
        assert(y && y<=65535 && y%kt==0 && done+y/kt<=n);
        for(unsigned i=0;i<9;++i){
            uint64_t delta=i==0?done*n*1024:i==3?done*p*2:0;
            assert(*static_cast<uint64_t*>(params[i])==v.args[i]+delta);
        }
        done+=y/kt;
    };
    tile_geometry::split_residue(v.index,v.grid[1],9,slots,visit);
    assert(done==n);
    auto reject=[&](unsigned id,unsigned grid){
        try{tile_geometry::split_residue(id,grid,9,slots,visit);assert(false);}
        catch(const std::invalid_argument&){}
    };
    reject(v.index,v.grid[1]-1);
    reject(v.index==15?56:15,v.grid[1]);
    ++v.args[5];reject(v.index,v.grid[1]);--v.args[5];
    v.args[3]=UINT64_MAX-15;reject(v.index,v.grid[1]);
}

static void verify_output(a84::Invocation v,unsigned image,unsigned n){
    const uint64_t rows=uint64_t(n)*n;
    assert(v.args.size()==9 && v.args[6]==rows && v.grid[1]<=65535);
    if(rows<=65535ull*64){assert(v.grid[1]==(rows+63)/64);return;}
    assert(v.index==image && v.grid[0]==4 && v.grid[2]==1);
    void* slots[9];
    for(unsigned i=0;i<9;++i)slots[i]=&v.args[i];
    uint64_t covered=0;
    auto visit=[&](unsigned y,void** packed){
        auto word=[&](unsigned i){return *static_cast<uint64_t*>(packed[i]);};
        assert(y && y<=65535 && (word(6)+63)/64==y && !word(7) && !word(8));
        assert(word(6)*512-1<=INT32_MAX && (word(6)%16==0)==(rows%16==0));
        for(unsigned i=0;i<6;++i)
            assert(word(i)==v.args[i]+((i==3||i==4)?0:covered*1024));
        covered+=word(6);
    };
    tile_geometry::split_output(v.index,v.grid[1],9,slots,visit);
    assert(covered==rows);
    try{tile_geometry::split_output(rows%16?36:17,v.grid[1],9,slots,visit);assert(false);}
    catch(const std::invalid_argument&){}
    v.args[0]=UINT64_MAX-15;
    try{tile_geometry::split_output(v.index,v.grid[1],9,slots,visit);assert(false);}
    catch(const std::invalid_argument&){}
}

// Exercise the exact host assembler with realistic relative addresses.
// No data-dependent decision is allowed to change the collective sequence.
static void verify_refiner_cp(unsigned m,unsigned degree){
    using namespace b109;
    using enum Role;
    const Plan p(m,degree), single(m);
    const tile_geometry::Square q(m,128,64);
    if(!q.band_projection()){
        assert(p.degree==1 && p.count()==single.count() && p.bank_elements()==single.bank_elements());
        return;
    }
    assert(p.stream_tm && p.degree==degree && p.channels_per_batch==32);
    const U channel=U(p.pitch)*p.pitch, plane=channel*512, part=plane/degree;
    const U bytes=tile_geometry::expanded_channel_bytes(p.pitch);
    assert(bytes==channel*2 && bytes*512==plane*2);
    if(p.pitch==4096){
        assert(channel*256-1==UINT32_MAX);
        assert(bytes*512==(1ull<<34));
        assert(bytes*(512/degree)==part*2);
    }
    const U bank=1ull<<38, z=2*bank, w=3*bank;
    const U high=bank+2*plane, scratch=U(flat_limit)*1024;
    assert(p.bank_elements()<single.bank_elements() && p.bank_elements()>=2*part+p.lead());
    assert(p.bank_elements()==plane+p.data_offset() && p.data_offset()*2>=3*scratch);
    assert(p.data_offset()>=U(p.slab)*5*m*512 && p.lead()==32*channel);
    for(U offset=0;offset<part;offset+=p.lead()){
        const U a=p.lead()+offset,b=part+a;
        assert(offset+p.lead()==a && a+p.lead()<=b && b+p.lead()<=p.bank_elements());
    }
    for(unsigned rank=0;rank<degree;++rank){
        const U slot=rank*part;
        assert((rank==0 || slot>=part) && slot+part<=plane);
    }
    unsigned idx=0;
    auto issue=[&](Role r,std::initializer_list<U> args){
        auto call=p.make(idx,r,args);
        p.check(call,idx++);
        b115::check_image(call);
        return call;
    };
    for(int dir=0;dir<2;++dir){
        unsigned done=0;
        p.visit_project([&](unsigned first,unsigned height){
            assert(first==done && U(height)*m*512<=p.lead());
            issue(in,{z+U(first)*m*1024,w,w+2048,bank});
            const U dst=bank+2*(p.lead()+U(first)*p.pitch);
            auto launch=issue(project,{bank,w,z,dst});
            assert(launch.grid[0]*64*degree==1024 && launch.grid[1]==height*q.projection_stride());
            assert(dst+2*((1024/degree-1)*channel+U(height)*p.pitch)<=bank+2*p.bank_elements());
            if(!first){
                launch.grid[0]=16;
                try{p.check(launch,idx-1);assert(false);}catch(const std::exception&){}
            }
            done+=height;
        });
        assert(done==m);
        done=0;
        p.visit_project([&](unsigned first,unsigned height){
            const U input=bank+U(first)*p.pitch*2, residual=z+U(first)*m*1024;
            assert(first==done && input+2*(511*channel+U(height)*p.pitch)<=high);
            assert(U(height)*m*1024<=scratch);
            auto col=issue(cols,{input,w,w+2048,high});
            assert(col.grid[0]==height*q.pages);
            if(first+height==m){
                try{p.make(idx-1,cols,{input,w,w+2048,input+2*(511*channel+U(height)*p.pitch)-16});assert(false);}
                catch(const std::exception&){}
            }
            issue(in,{residual,w,w+2048,high+scratch});
            auto op=issue(out,{high,high+scratch,residual,w,w+524288,high+2*scratch});
            assert(op.args[6]==height*m);
            done+=height;
        });
        assert(done==m);
    }
    assert(p.step(idx).role==ta);
    for(;idx<p.steps.size();++idx){
        const auto op=b115::refiner(p,idx);
        p.check(op,idx);
        b115::check_image(op);
    }
}
// Run with headers generated by materialize.py. Only host-side invocations.
int main(){
    // The atom-pair plane is a dense host allocation. Independently check
    // the exact descriptor and the physical attention geometry on device.
    static_assert(b63::atom_capacity(23170) && !b63::atom_capacity(23171));
    static_assert(!b63::atom_capacity(0) && !b63::atom_capacity(UINT64_MAX));
    std::set<unsigned> atom_ids;
    for(unsigned a=16384;a<=23170;++a){
        b63_info info{};
        info.atoms=a;
        b63_view field{"bond_mask","i8",2,{a,a},8ull*a*a,nullptr,nullptr};
        assert(b63::valid_storage(info,field));
        field.bytes-=8;
        assert(!b63::valid_storage(info,field));
        const ode_request::Shape s{2047,3980,int(a),1,{101,102}};
        ode_request::Binding20 binding(&s);
        assert(s.family()=="large");
        const unsigned windows=(a+31)/32;
        assert(s.windows()==int(windows));
        assert(s.atom_ln()==windows/64+unsigned(windows%64>=16));
        const auto op=a95::plan(23,b115::x,b115::w,b115::b,b115::y,b115::u,b115::v);
        a95::check(op,2);
        assert(op.args[7]==a && op.args[8]==windows && op.grid[0]==20*windows);
        assert(op.args[11]==a*256 && op.args[24]==a*128);
        atom_ids.insert(op.index);
    }
    assert((atom_ids==std::set<unsigned>{23,150,151,152}));
    for(unsigned bad:{0u,3u,16u}){
        try{(void)b109::Plan(4000,bad);assert(false);}catch(const std::exception&){}
    }
    using namespace ode_request;
    unsigned accepted=0,local=0;
    std::set<unsigned> variants;
    for(unsigned n=2048;n<=3344;++n){
        for(unsigned image:{n%4?17u:36u,n%4?52u:39u}){
            a84::Invocation v{image,128,49152,{4,tile_geometry::output_grid(n*n),1},
                {1ull<<38,2ull<<38,3ull<<38,4ull<<38,5ull<<38,6ull<<38,n*n,0,0}};
            verify_output(v,image,n);
        }
    }
    // Exercise the same geometry used to allocate the KVQG and output
    // buffers. A direct launch cannot use a borrowed confidence tail.
    unsigned msa_adjustments=0;
    for(unsigned n=725;n<=3344;++n){
        const b114::Geo g(n);
        unsigned pos=0,part=0;
        g.msa_rows([&](unsigned first,unsigned rows){
            assert(first==pos && rows>0 && first+rows<=n);
            auto conf=g.band(part);
            if(g.guarded()){
                assert(first==conf.first && rows==conf.second);
            }else{
                const uint64_t q=1ull<<38;
                auto op=g.gate(first,q,2*q,3*q);
                assert(op.index==61 && op.grid[1]==4*rows);
                assert(first==part*g.slab && rows==std::min(g.slab,n-first));
                if(conf.second<rows)++msa_adjustments;
            }
            pos+=rows;
            ++part;
        });
        assert(pos==n && part==g.parts());
    }
    assert(msa_adjustments>0);
    for(unsigned n=1919;n<=3344;++n){
        const auto m=std::min(2*n,4096u);
        const Shape s{int(n),int(m),int(n*6),1,{101,102}};
        assert(s.family()=="large");
        const bool span=n>1920 && n<=2048;
        const b114::Geo g(n);
        if(n>2048){
            assert(uint64_t(g.p)*g.p*256-1<=UINT32_MAX && g.split_confidence() && !span);
            for(unsigned dir:{0u,1u}){
                const auto image=(n%16==0?49:n%4==0?47:45)+dir;
                unsigned pos=0;
                auto visit=[&](unsigned first,unsigned count,unsigned start){
                    assert(first==pos && first+count<=n && count*n<=65536);
                    assert((count*n%16==0)==(n*n%16==0) && start+dir==image);
                    pos+=count;
                };
                tile_geometry::project_bands(n,image,visit);
                assert(pos==n);
                try{tile_geometry::project_bands(n,image+2,visit);assert(false);}
                catch(const std::invalid_argument&){}
            }
        }else if(n>2032){
            assert(uint64_t(g.p)*g.p*512-1==INT32_MAX);
            assert(uint64_t(g.n)*g.n*512-1<=INT32_MAX);
            assert(g.split_confidence() && g.parts()>1);
            // 8 GiB output must not alias the input's last 16 bytes.
            const uint64_t x=1ull<<36,w=2*x;
            auto op=g.tm(1,{x,w,x,x+(1ull<<32)});
            assert(op.index==(n%16?58:57) && op.grid[1]==16*n);
            try{g.tm(1,{x,w,x,x+(1ull<<32)-16});assert(false);}
            catch(const std::exception&){}
        }
        assert(spatial_span(n)==span);
        const b111::Plan conf(n);
        const bool replay=uint64_t(n)*n*512>(1ull<<31);
        assert(conf.replay==replay);
        const unsigned stages=replay?5:4;
        for(unsigned block:{0u,1u,19u}){
            for(unsigned dir:{0u,1u}){
                const auto i=block*conf.per_block+dir*stages;
                for(unsigned j=0;j<4;++j)
                    assert(conf.logical_slot(i+j+unsigned(replay && j>=2))==4*dir+j);
                if(replay){
                    assert(b115::confidence(conf,i)==b115::confidence(conf,i+2));
                    try{conf.check(b115::confidence(conf,i+3),i+2);assert(false);}
                    catch(const std::exception&){}
                }
            }
            assert(conf.logical_slot(block*conf.per_block+2*stages)==8);
            assert(conf.logical_slot((block+1)*conf.per_block-1)==16+2*b114::ceildiv(g.m,524288));
        }
        if(span)assert(conf.span);
        assert(conf.local_tiles==((n+63)/64%16==0));
        if(n>2048){
            // Exercise b111's actual confidence loop, including a real
            // penultimate-page transfer to a short aligned tail. The
            // scheduler and the caller must agree about every offset.
            uint64_t first=0;
            g.bands([&](unsigned start,unsigned rows){
                assert(start==first && start%16==0 && rows<=g.slab);
                const uint64_t q=1ull<<38,tile=2*q,mask=3*q+start*n,dst=4*q+uint64_t(start)*n*1024;
                if(start+rows<n || g.wide_aligned()){
                    unsigned next=0;
                    g.paired(start,rows,q,tile,mask,dst,[&](const auto& v){
                        assert(v.index==(n%16?1u:116u) && v.args[27]>1 && !(v.args[27]%2));
                        const uint64_t off=uint64_t(next)*n;
                        assert(v.args[0]==q+off*4096 && v.args[5]==dst+off*1024);
                        next+=v.args[27];
                    });
                    assert(next==rows);
                }else assert(g.guarded_core(rows,q,tile,mask,dst).args[26]==rows);
                first+=rows;
            });
            assert(first==n);
            for(unsigned i=0;i<conf.per_block;++i){
                const auto v=b115::confidence(conf,i);
                if(conf.logical_slot(i)==3 || conf.logical_slot(i)==7)
                    verify_output(v,n%4?52u:39u,n);
                verify_pg(v,n);
                b115::check_image(v);
            }
        }
        if(conf.local_tiles){
            ++local;
            std::map<unsigned,unsigned> freq;
            for(unsigned i=0;i<conf.per_block;++i){
                assert(conf.lane(i)!=1);
                if(conf.logical_slot(i)==3 || conf.logical_slot(i)==7)
                    verify_output(b115::confidence(conf,i),n%4?52u:39u,n);
                ++freq[conf.logical_slot(i)];
            }
            for(auto k:{8,11,12,15})assert(freq[k]==1);
            for(auto k:{9,10,13,14})assert(freq[k]==g.parts());
            try{(void)g.tiled_pack(1ull<<34,2ull<<34);assert(false);}catch(const std::exception&){}
        }
        for(unsigned depth:{125u,1280u}){
            const a105::Schedule plan(n,depth);
            g.verify_count(depth,plan.commands.size());
            unsigned seen=0;
            for(unsigned i=0;i<plan.commands.size();++i){
                const auto& v=plan.commands[i];
                plan.check(i,v);
                verify_pg(v,n);
                if(v.index==17 || v.index==36)verify_output(v,n%4?17u:36u,n);
                if(span && (v.index==4 || v.index==54 || v.index==57 || v.index==58)){
                    ++seen;
                    variants.insert(v.index);
                    assert(v.args[0]==v.args[2] && v.args[4]==n && v.args[5]==g.p/8);
                    assert(v.args[6]==(n*g.p+127)/128 && v.grid[1]==v.args[6]);
                    auto bad=v;
                    bad.args[2]+=16;
                    try{plan.check(i,bad);assert(false);}catch(const std::exception&){}
                }
            }
            assert(seen==(span?8u:0u));
            b115::register_images(plan,m,[](const auto&){});
        }
        ++accepted;
    }
    assert(accepted==1426 && local==128 && variants.size()==4);
    // Production schedule and image ABI across the old and new row regimes.
    // Reconstruct the packed and replay pointers on both directions. The
    // synthetic addresses must never be passed to the device.
    unsigned compact=0, tall=0, borrowed=0, preserved=0;
    for(unsigned m=1440;m<=4096;++m){
        for(unsigned world:{2u,4u,8u})verify_refiner_cp(m,world);
        const b109::Plan p(m);
        const tile_geometry::Square q(m,128,64);
        using U=std::uint64_t;
        const U plane=U(p.pitch)*p.pitch*512, lead=p.lead();
        if(!p.stream_tm){
            assert(q.use_span() || plane<4ull*b109::flat_limit*512);
            assert(!q.band_projection() && lead==0);
            ++preserved;
            continue;
        }
        assert(p.replay && p.warp && p.slab<m);
        if(q.band_projection()){assert(p.channels_per_batch==32);++tall;}
        else{assert(!q.use_span() && p.channels_per_batch==128);++compact;}
        assert(lead>=U(b109::flat_limit)*512 && plane%lead==0);
        const U low=std::max(U(p.slab)*5*m,U(3)*b109::flat_limit)*512;
        if(low>plane)++borrowed;
        assert(p.data_offset()==std::max(plane,low));
        assert(low<=plane+lead && (low%8)==0);
        // [C chunk, A chunk] are adjacent, B is a full plane higher.
        for(U offset=0;offset<plane;offset+=lead){
            const U a=lead+offset, b=plane+a;
            assert(offset+lead==a && a+lead<=b && b+lead<=2*plane+lead);
        }
        const U bank=1ull<<38,z=2ull<<38,w=3ull<<38;
        unsigned index=0;
        auto issue=[&](b109::Role role,std::initializer_list<a84::U> args){
            const auto op=p.make(index,role,args);
            p.check(op,index++);
            b115::check_image(op);
            return op;
        };
        using enum b109::Role;
        for(int dir=0;dir<2;++dir){
            unsigned done=0;
            p.visit_project([&](unsigned first,unsigned r){
                assert(first==done && r && first+r<=m && U(r)*m*512<=lead);
                auto n=issue(in,{z+U(first)*m*1024,w,w+2048,bank});
                assert(n.args[4]==r*m);
                auto v=issue(project,{bank,w,z,bank+2*(lead+U(first)*p.pitch)});
                assert(v.grid[1]==r*q.projection_stride() && v.grid[1]<=65535);
                assert(v.index==(m%16?15u:56u) && v.args[4]==m);
                done+=r;
            });
            assert(done==m);
            issue(cols,{bank,w,w+2048,bank+2*plane});
            done=0;
            p.output_bands().visit([&](unsigned first,unsigned r){
                assert(first==done && r>1 && U(r)*512<=lead);
                U delta=U(first)*1024;
                auto n=issue(in,{z+delta,w,w+2048,bank+4*plane});
                assert(n.args[4]==r);
                auto v=issue(out,{bank+2*plane+delta,bank+4*plane,z+delta,w,w+524288,bank+delta});
                assert(v.args[6]==r);
                done+=r;
            });
            assert(done==p.rows);
        }
        assert(p.step(index).role==ta);
    }
    assert(compact && tall && borrowed && preserved);
    std::cout<<"compact "<<compact<<" tall "<<tall<<" borrowed "<<borrowed<<" preserved "<<preserved<<"\n";
    // Check every expanded width in the final row-tile class. Exercise
    // actual invocation assembly for both directions and all stream tails.
    for(unsigned m=3968;m<=4096;++m){
        const tile_geometry::Square q(m,128,64);
        assert(refiner_capacity(m) && q.band_projection());
        const b109::Plan plan(m);
        const unsigned stride=q.projection_stride();
        assert(stride==(m==3968?31u:33u) && stride%16!=0);
        unsigned covered=0, masked=0;
        for(unsigned tile=0;tile<stride;++tile){
            const unsigned begin=128*tile;
            if(begin>=m){++masked;continue;}
            assert(begin==covered);
            covered+=std::min(128u,m-begin);
        }
        assert(covered==m && masked==unsigned(m>3968));
        unsigned rows=0;
        for(unsigned i=0;i<plan.steps.size();++i){
            const auto step=plan.steps[i];
            if(step.role!=b109::Role::project)continue;
            const auto v=plan.make(i,step.role,{1ull<<38,2ull<<38,3ull<<38,4ull<<38});
            assert(v.index==(m%16?15u:56u));
            assert(v.args[4]==m && v.args[5]==q.pitch/8 && v.args[6]==stride);
            assert(v.grid[1]==step.size*stride && v.grid[1]<=65535);
            assert(rows%m+step.size<=m);
            rows+=step.size;
        }
        assert(rows==2*m);
    }
    static_assert(tile_geometry::expanded_width(4096) && tile_geometry::expanded_width(4097));
    static_assert(!tile_geometry::expanded_width(0) && !tile_geometry::expanded_width(UINT64_MAX));
    assert(refiner_capacity(4097) && !refiner_capacity(UINT32_MAX));
    for(uint64_t bad:{0ull,4081ull,4097ull,8192ull,~0ull}){
        try{(void)tile_geometry::expanded_channel_bytes(bad);assert(false);}
        catch(const std::invalid_argument&){}
    }
    for(unsigned m=4097;m<=5792;++m){
        if(m*m%524288==1)continue;
        assert(refiner_capacity(m));
        const b109::Plan q(m);
        unsigned end=0;
        q.norm_bands([&](unsigned start,unsigned count){
            assert(start==end && count && start%m==0 && count%m==0);
            assert(uint64_t(count)*512<=INT32_MAX);
            end+=count;
        });
        assert(end==m*m);
        uint64_t ta=0, apb=0;
        for(auto step:q.steps){
            if(step.role==b109::Role::ta) ta+=step.size;
            if(step.role==b109::Role::apb) apb+=step.size;
        }
        assert(ta==2*m*m && apb==m*m);
    }
    for(uint64_t n=2623;n<=3344;n++){
        assert(residue_capacity(n) && tile_geometry::residue_grid(n)<=65535);
        const uint64_t size=624*n*n;
        b63_info info{};info.n=n;
        b63_view d{"template_distogram","f4",4,{4,n,n,39},size,nullptr,nullptr};
        assert((size>UINT32_MAX)==(n>2623));
        assert(b63::valid_storage(info,d));
        d.bytes=uint32_t(size); if(n>2623)assert(!b63::valid_storage(info,d));
        d.bytes=size;d.dims[1]--;assert(!b63::valid_storage(info,d));
        d.dims[1]++;d.dtype[0]='i';assert(!b63::valid_storage(info,d));
        d.dtype[0]='f';d.rank--;assert(!b63::valid_storage(info,d));
        d.rank++;info.n=UINT64_MAX;assert(!b63::valid_storage(info,d));
        assert(n*n*156<=INT32_MAX && n*n*48<=(512ull<<20));
    }
    assert(2850*((2850+127)/128)>65535);
    assert(residue_capacity(2896) && residue_capacity(2897) && !residue_capacity(3345) && !residue_capacity(UINT64_MAX));
    for(const Shape& bad:{Shape{3345,4080,16384,1,{}}, Shape{2048,4097,16384,1,{}},
                          Shape{2047,4080,23171,1,{}}}){
        try{(void)bad.family();assert(false);}catch(const Unsupported&){}
    }
    std::cout<<"plans "<<accepted<<" local confidence packs "<<local<<" span variants "<<variants.size()<<"\n";
}
