// Applied only for adaptive recycling. A global average can hide a moving
// interface when a large chain accounts for most tokens. Give each chain
// the same number of quantiles, preserving both directions of each pair.
class ChainDrift {
    at::Tensor pick, pairs, previous;
    int64_t count=0, width=0, tokens=0;
public:
    explicit ChainDrift(const at::Tensor& ids) {
        if(!adapt() || compress())return; // BOTH observes global drift, as in RC6.
        check375(ids.is_cpu() && ids.dim()==1 && ids.numel()>0 && ids.scalar_type()==at::kLong);
        std::map<int64_t,std::vector<int64_t>> chains;
        auto c=ids.contiguous();
        tokens=c.numel();
        for(int64_t i=0;i<tokens;++i)chains[c.data_ptr<int64_t>()[i]].push_back(i);
        count=chains.size();
        if(count<2)return;
        width=std::max<int64_t>(1,64/count);
        std::vector<int64_t> chosen, flat;
        for(const auto& entry:chains){
            const auto& rows=entry.second;
            for(int64_t j=0;j<width;++j)chosen.push_back(rows.at((2*j+1)*rows.size()/(2*width)));
        }
        for(auto i:chosen)for(auto j:chosen)flat.push_back(i*tokens+j);
        pick=at::tensor(chosen,at::kLong);
        pairs=at::tensor(flat,at::kLong);
    }
    bool active()const{return count>1;}
    template<class Normalize>
    void observe(unsigned k,const at::Tensor& z,const at::Tensor& sn,const at::Tensor& zn,
                 const at::Tensor& old_s,const at::Tensor& old_z,Normalize normalize,
                 double& ds,double& dz){
        check375(z.dim()==3 && z.is_contiguous() && z.size(0)==tokens &&
                 z.size(1)==tokens && sn.size(0)==tokens && sn.device()==z.device());
        if(pick.device()!=sn.device()){
            pick=pick.to(sn.device());
            pairs=pairs.to(z.device());
        }
        at::Tensor current=normalize(z.view({tokens*tokens,z.size(-1)}).index_select(0,pairs));
        if(k>=3){
            auto ds0=(sn-old_s).square().mean(-1);
            auto dz0=(zn-old_z).square().mean();
            auto per_s=ds0.index_select(0,pick).view({count,width}).mean(1);
            auto per_z=(current-previous).square().view({count,width,count,width,-1}).mean(at::IntArrayRef{1,3,4});
            auto drift=at::stack({ds0.mean(),dz0,per_s.max(),per_z.max()}).cpu();
            check375(at::isfinite(drift).all().item<bool>());
            auto movement=[](double mean,double worst) {
                return std::max(mean,1.5*worst);
            };
            const auto* d=drift.data_ptr<float>();
            ds=movement(d[0],d[2]);
            dz=movement(d[1],d[3]);
            std::fprintf(stdout,"CHAIN_DRIFT %u %u %lld %lld %.17g %.17g %.17g %.17g\n",
                         state.calls,k,static_cast<long long>(count),static_cast<long long>(width),
                         d[0],d[1],d[2],d[3]);
        }
        previous=std::move(current);
    }
};
