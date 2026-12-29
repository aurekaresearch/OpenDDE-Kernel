// One pool per entity; expand copies as physical columns. Pairing support
// and the log-rank both count every physical chain, even identical copies.
// Hash pins and first-record query checks precede all paths here.
inline b57::Inputs assemble_chains(const Layout& l,const vector<string>& paired,
                                  const vector<string>& unpaired,uint32_t seed,bool depth_only){
    using namespace pair65;
    const size_t count=l.jobs.size(),width=l.sequence.size();
    check(count>1 && paired.size()==count && unpaired.size()==count,"MSA entity count");
    const bool join=any_of(l.jobs.begin()+1,l.jobs.end(),[&](const auto& j){
        return j.query!=l.jobs.front().query;
    });
    vector<Side> sides;
    sides.reserve(count);
    b57::Inputs out;
    out.inference_seed=seed;out.tokens=width;
    size_t paired_cells=0, pool_cells=0;
    for(size_t i=0;i<count;++i){
        auto& s=sides.emplace_back(l.jobs[i].query.size(),paired[i],unpaired[i]);
        paired_cells+=s.raw.size()*s.n;
        pool_cells+=s.pool.rows.size()*s.n;
        ode_request::domain(paired_cells<=(size_t(16)<<20) && pool_cells<=(size_t(64)<<20),
                            "aggregate chain MSA capacity");
        out.pair_rows+=s.raw.size();out.raw_rows+=s.pool.total;out.unique_rows+=s.pool.rows.size();
    }

    // Empty hits denote stock's synthetic all-gap row (-1). With no
    // heterologous sequence, retain the query placeholder AND the unpaired
    // query row, just like the monomer/homomer path.
    using Hit=vector<size_t>;
    const auto missing=size_t(-1);
    vector<Hit> selected(1,Hit(count,0));
    if(join){
        map<string,size_t> support;
        // Stock inserts species in chain order, lexically within each chain.
        vector<string> species;
        for(size_t i=0;i<count;++i){
            for(const auto& [key,_]:sides[i].by_id){
                if(!support[key])species.push_back(key);
                support[key]+=l.copies[i];
            }
        }
        map<size_t,vector<string>,greater<>> groups;
        for(const auto& key:species)if(support[key]>1)groups[support[key]].push_back(key);
        for(auto& s:sides){
            for(const auto& [key,idx]:s.by_id)if(idx.size()>1 && support.at(key)>1){
                order_repeated_hits(s);
                break;
            }
        }
        for(const auto& [_,keys]:groups){
            vector<Hit> hits;
            vector<double> ranks;
            const size_t limit=(size_t(8)<<20)/count;
            ode_request::domain(keys.size()<=limit,"species table capacity");
            for(const auto& key:keys){
                vector<pair<size_t,const vector<size_t>*>> members;
                size_t take=600; // stock max_paired_per_species
                for(size_t i=0;i<count;++i){
                    auto found=sides[i].by_id.find(key);
                    if(found==sides[i].by_id.end())continue;
                    take=min(take,found->second.size());
                    members.emplace_back(i,&found->second);
                }
                ode_request::domain(take<=limit-ranks.size(),"species table capacity");
                for(size_t j=0;j<take;++j){
                    double rank=0.;
                    Hit hit(count,missing);
                    for(auto [i,positions]:members){
                        const size_t index=hit[i]=positions->at(j);
                        rank+=double(l.copies[i])*log(double(index)+1.e-10);
                    }
                    hits.push_back(std::move(hit));
                    ranks.push_back(rank);
                }
            }
            vector<size_t> order(hits.size());
            iota(order.begin(),order.end(),size_t(0));
            sort(order.begin(),order.end(),[&](size_t a,size_t b){return ranks[a]<ranks[b];});
            const double chains=double(l.names.size());
            const double gap=chains==2 ? 1.e-4 : chains*max(1.e-4,1.e-5*chains);
            for(size_t j=1;j<order.size();++j){
                if(ranks[order[j]]-ranks[order[j-1]]<=gap){
                    order=reference_rank_order(hits,l.copies,l.names.size());
                    break;
                }
            }
            for(auto i:order){
                if(selected.size()==8192)break;
                selected.push_back(std::move(hits[i]));
            }
            if(selected.size()==8192)break;
        }
    }
    vector<Hit> kept;
    for(auto& indices:selected){
        bool nongap=false;
        for(size_t i=0;i<count;++i){
            auto& s=sides[i];
            if(indices[i]==missing){s.excluded.insert(string(s.n,char(31)));continue;}
            const auto& row=s.raw.at(indices[i]);
            if(join)s.excluded.insert(row.ids);
            nongap|=!row.empty();
        }
        if(nongap)kept.push_back(std::move(indices));
    }
    check(!kept.empty(),"empty paired MSA");
    size_t unpaired_rows=0;
    for(auto& s:sides){
        size_t live=0;
        for(const auto& raw:s.pool.rows)live+=!s.excluded.contains(Row(raw,s.n).ids);
        unpaired_rows=max(unpaired_rows,live);
    }
    unpaired_rows=min(unpaired_rows,16384-kept.size());
    out.depth=kept.size()+unpaired_rows;
    out.paired=kept.size();out.unpaired=max<size_t>(1,unpaired_rows);
    check(width && out.depth<=(size_t(32)<<20)/width,"merged MSA budget");
    if(depth_only)return out;
    const size_t elements=width*out.depth;
    out.msa.assign(elements,31);out.mask.assign(elements,1);out.del.resize(elements);
    out.has.resize(elements);out.value.resize(elements);
    out.profile.resize(width*32);out.mean.resize(width);

    size_t base=0;
    for(size_t i=0;i<count;++i){
        const auto& s=sides[i];
        auto emit=[&](size_t r,const Row& row){
            for(size_t copy=0;copy<l.copies[i];++copy)
                pair65::store(out,width*r+base+copy*s.n,row);
        };
        size_t cursor=0;
        for(const auto& indices:kept){
            if(indices[i]!=missing)emit(cursor,s.raw.at(indices[i]));
            ++cursor;
        }
        // Profiles and deletion means use the whole deduplicated pool,
        // BEFORE pair cleanup and the final global depth crop.
        vector<uint64_t> hist(s.n*32),ins(s.n);
        for(const auto& raw:s.pool.rows){
            Row row(raw,s.n);
            for(size_t k=0;k<s.n;++k){
                ++hist[32*k+size_t(row.ids[k])];ins[k]+=row.counts[k];
            }
            if(cursor<out.depth && !s.excluded.contains(row.ids))emit(cursor++,row);
        }
        const double div=double(s.pool.rows.size());
        for(size_t copy=0;copy<l.copies[i];++copy){
            for(size_t k=0;k<hist.size();++k)out.profile[32*base+k]=float(double(hist[k])/div);
            for(size_t k=0;k<s.n;++k)out.mean[base+k]=float(double(ins[k])/div);
            base+=s.n;
        }
    }
    check(base==width,"merged MSA columns");
    return out;
}
