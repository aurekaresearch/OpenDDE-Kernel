#pragma once
#include "recycle.hpp"
#include "bulk70.hpp"
#include "pair_session.hpp"
namespace bulk70 {
// Full-width inference only. Keep the checkpoint BF16 single weights in their
// consumer type. No channel reordering, cropping or heuristic selection.
inline Weights medium(Weights w,const b48::Plan& p,const std::vector<b48::Region>& slots,
                      unsigned compression,T bank) {
    using b48::U;
    const auto device=bank.device();
    c10::impl::ExcludeDispatchKeyGuard disable(device.is_cpu()?c10::DispatchKey::AutocastCPU:c10::DispatchKey::AutocastCUDA);
    need(w.size()==57&&bank.is_contiguous()&&bank.scalar_type()==at::kByte&&
         bank.nbytes()==17885184&&uintptr_t(bank.data_ptr())%256==0&&!bank.requires_grad()&&
         slots.size()==28&&!at::GradMode::is_enabled()&&!c10::InferenceMode::is_enabled(),"bank70");
    auto route=pair53::Session::route();
    b48::validate(p,route);
    auto plan=b66::plan(p.layer,p.n);
    need(compression==0,"strict full width");
    auto take=[&](const S& k,const D& shape){
        auto v=w.extract(k);
        need(!v.empty(),"source70");
        T t=std::move(v.mapped());
        need(t.device()==device&&t.sizes().equals(shape)&&t.is_contiguous()&&!t.requires_grad()&&
             t.scalar_type()==at::kBFloat16,"shape70");
        return t;
    };
    Weights outputs,tail;
    for(auto& r:plan.roles)tail.emplace(r.suffix,take(r.suffix,r.shape));
    auto put=[&](S name,T t){need(outputs.emplace("w."+name,std::move(t)).second,"twice70");};
    for(bool in:{false,true}){
        S d=in?"in":"out",root="tri_mul_"+d+".";
        std::vector<T> pg;
        for(auto side:{"a","b"}){
            auto a=take(root+"linear_"+side+"_p.weight",{512,512});
            auto b=take(root+"linear_"+side+"_g.weight",{512,512});
            pg.push_back(at::stack({a,b},1));
        }
        auto raw=at::cat(pg,0).view({2,512,1024});
        put("tm."+d+".pg",raw.view({2048,512}));
    }
    for(unsigned dir:{0u,1u}){
        S d=dir?"end":"start",root="tri_att_"+d+".";
        std::vector<T> parts;
        for(auto l:{"k","v","q","g"})
            parts.push_back(take(root+"mha.linear_"+l+".weight",{512,512}).view({16,32,512}));
        auto q=at::stack(parts,1);
        put("ta."+d+".kvqg",q.view({2048,512}));
    }
    S pt="pair_transition.linear_no_bias";
    auto a=take(pt+"_a.weight",{2048,512});
    auto b=take(pt+"_b.weight",{2048,512});
    auto ab=at::stack({a,b},1);
    put("pt.ab",ab.view({4096,512}));
    need(outputs.size()==5&&w.size()==23&&tail.size()==16,"roles70");
    // Apply the identical stable head permutation to QKV+gate, bias and O.
    // All 16 heads remain available for the last pass. No source tensor is mutated.
    if(recycle36::compress()){
        for(unsigned dir:{0u,1u}){
            S d=dir?"end":"start",root="tri_att_"+d+".";
            auto ids=at::empty({16},at::TensorOptions().device(at::kCPU).dtype(at::kLong));
            recycle36::order(p.layer,dir,ids.data_ptr<int64_t>());
            auto order=ids.to(device);
            auto& q=outputs.at("w.ta."+d+".kvqg");
            q=q.view({16,128,512}).index_select(0,order).view({2048,512});
            auto& bias=w.at(root+"linear.weight");
            auto& out=w.at(root+"mha.linear_o.weight");
            bias=bias.view({16,512}).index_select(0,order);
            out=out.view({512,16,32}).index_select(1,order).view({512,512});
        }
    }
    size_t j=0; U offset=0;
    for(const auto& buf:p.buffers){
        if(!buf.id.starts_with("w."))continue;
        auto id=buf.id.substr(2);
        if(single(id))continue;
        auto& s=slots.at(j++);
        need(buf.id==s.base&&s.address==offset&&s.capacity==buf.bytes&&
             s.address<=bank.nbytes()&&s.capacity<=bank.nbytes()-s.address,"slot70");
        offset+=(s.capacity+255)/256*256;
        D shape(buf.shape.begin(),buf.shape.end());
        T v;
        if(buf.source=="packed/"+id){
            auto found=outputs.extract(s.base);need(!found.empty(),"layout70");
            v=std::move(found.mapped());
        }else {
            need(buf.source=="raw/"+id,"binding70");
            v=take(id,shape);
        }
        if(buf.type=="f32")v=owner().material(v.view(at::kShort),true);
        need(v.scalar_type()==(buf.type=="bf16"?at::kBFloat16:at::kFloat)&&
             v.nbytes()==s.capacity&&v.sizes().equals(shape)&&v.is_contiguous(),"bytes70");
        bank.narrow(0,s.address,s.capacity).copy_(v.view(at::kByte).view({-1}));
    }
    need(j==28&&offset==bank.nbytes()&&outputs.empty()&&w.empty(),"final70");
    return tail;
}
} // namespace bulk70
