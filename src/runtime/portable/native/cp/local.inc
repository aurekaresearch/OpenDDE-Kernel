
// Invoked only after the unmodified full plan, metadata and graph proof.
// Retain the full scheduling model. Lower only the three independent
// projection intermediates, never the output of a collective or a K axis.
void Program::localize(unsigned n,unsigned world){
    need((world==2 || world==4 || world==8) && physical_world==1 &&
         destination==Destination::private_scratch && carry_plan && n>128,
         "CP workspace policy");
    const auto route=pair53::Session::route();
    const auto p=b48::make(n,0,route);
    const auto logical=arena::private_result(p,route);
    const auto local=arena::private_result(p,route,world);
    const U plane=U(n)*n*1024, pad=U(p.pitch)*p.pitch*1024;
    need(logical.bytes==extents[1]+plane && local.bytes>plane &&
         local.bytes<=logical.bytes,"CP workspace extent");
    const auto bytes=local.bytes-plane;
    struct Span {const b48::Buffer& b; U old, off, size;};
    vector<Span> spans;
    auto find=[](const arena::Layout& l,const string& id){
        for(auto& v:l.relative)if(v.base==id)return v;
        throw invalid_argument("CP missing region");
    };
    unsigned count=0;
    for(auto& b:p.buffers)if(b.source=="temp"){
        auto before=find(logical,b.id),after=find(local,b.id);
        const U extent=arena::projection_bytes(b,p,world);
        need(before.capacity==aligned(b.bytes) && after.capacity==aligned(extent)
             && extent && extent<=b.bytes && !(after.address%256),"CP placement");
        if(before.address==extents[1]){
            // Already mapped to the private result; may not move into scratch.
            need(after.address==bytes && extent==b.bytes && after.capacity<=plane,"CP suffix");
            continue;
        }
        if(extent<b.bytes)++count;
        need(before.address<extents[1] && before.capacity<=extents[1]-before.address &&
             after.address<bytes && after.capacity<=bytes-after.address,"CP interval");
        for(const auto& v:spans){
            if(after.address+after.capacity<=v.off || v.off+aligned(v.size)<=after.address)continue;
            need(b.first>v.b.last || v.b.first>b.last,"CP live overlap");
            // PT residual and the next block's TM LN share the fused call.
            auto seam=[](const auto& a,const auto& z){
                return a.id=="tm.out.xin" && (z.id=="ta.end.res" || z.id=="pt.update");
            };
            need(!seam(b,v.b) && !seam(v.b,b),"CP carry overlap");
        }
        spans.push_back({b,before.address,after.address,extent});
    }
    // A last slice containing just one row would have an unchanged extent.
    need(count==4+(p.n*p.n+route.pt_rows-1)/route.pt_rows-(p.n*p.n%route.pt_rows==1),
         "CP projection coverage");
    // Reused offsets are ambiguous without the command's logical lifetime.
    // Rebase original patch objects in place; referenced fields remain stable.
    for(auto& fix:patches)if(fix.base==1){
        auto& cmd=commands.at(fix.command);
        const auto& op=p.ops.at(cmd.op);
        const Span* found=nullptr;
        for(auto& v:spans){
            if(int(cmd.op)<v.b.first || int(cmd.op)>v.b.last ||
               fix.offset<v.old || fix.offset-v.old>=v.b.bytes)continue;
            need(!found,"CP ambiguous offset");found=&v;
        }
        need(found && *fix.field==origin[1]+fix.offset,"CP relocation order");
        auto& v=*found;
        U sub=fix.offset-v.old;
        const auto& id=v.b.id;
        if(id=="tm.out.ab" || id=="tm.in.ab"){
            if(auto g=get_if<b50b::Gemm>(&cmd.payload)){
                need(g->batch==512 && g->k==int(p.pitch) && g->m==g->k && g->n==g->k &&
                     g->stride_b==pad/1024 && g->stride_a==g->stride_b &&
                     ((fix.field==&g->a && sub==pad) || (fix.field==&g->b && !sub)),
                     "CP BMM split");
                sub/=world;
                need(sub+pad/world<=v.size,"CP side extent");
            }else if(auto z=get_if<b50b::Zero2D>(&cmd.payload)){
                need(fix.field==&z->dst && (op.label.ends_with(".zeroRows") ||
                     op.label.ends_with(".zeroCols")) && z->height && !(z->height%world),
                     "CP padding");
                z->height/=world;
                need(sub+(z->height-1)*z->pitch_bytes+z->width_bytes==v.size,"CP padding end");
            }else need(!sub && op.label.ends_with(".pg"),"CP PG offset");
        }else if(v.size<v.b.bytes){
            need(!sub && (op.label.ends_with(".heads") || op.label.ends_with(".attention")
                       || op.label.ends_with(".swi") || op.label.ends_with(".output")),
                 "CP hidden consumer");
        }
        need(sub<v.size && (!(sub%16) || holds_alternative<b50b::Zero2D>(cmd.payload)),
             "CP view offset");
        fix.offset=v.off+sub;
    }
    physical_world=world;
    extents[1]=bytes;
}
