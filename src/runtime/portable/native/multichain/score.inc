                // On two chains this is the global score. Otherwise both
                // axes, frame validity AND length normalization are local.
                auto pv=iptm;
                if(nc>2){
                    auto fr2=valid.index({pair});
                    if(!fr2.any().item<bool>())pv=detail::zero({1},options);
                    else{
                        const double scale=1.24*std::pow(double(std::max<I>(fr2.numel(),19)-15),1./3.)-1.8;
                        auto bins=b81::detail::centers(32.,64,cpu);
                        auto ww=at::reciprocal(1.+at::pow(bins/scale,2)).to(dev);
                        auto ids=asym.index({pair});
                        auto other=ids.unsqueeze(0).ne(ids.unsqueeze(1));
                        auto slice=pae_prob.index({Slice(),pair,Slice(),Slice()})
                                           .index({Slice(),Slice(),pair,Slice()});
                        auto expected=(slice*ww).sum(-1);
                        pv=best((expected*other).sum(-1)/(1.e-8+other.sum(-1)),fr2);
                    }
                }
