// Stock calls argsort on an object array, not a stable sort on species.
// Equal keys can change order after a partition; unmatched headers and
// the query participate too. Integer labels here encode lexical order.
// The CPU conformance test checks the entire permutation against NumPy.
// Reject pathological partitions rather than guess a fallback sort order.
inline vector<size_t> species_permutation(const vector<size_t>& keys){
    vector<size_t> rows(keys.size());
    iota(rows.begin(),rows.end(),size_t(0));
    auto key=[&](size_t p){return keys[rows[p]];};
    auto order=[&](size_t a,size_t b){
        if(key(a)>key(b))swap(rows[a],rows[b]);
    };
    unsigned budget=0;
    for(size_t n=keys.size();n>1;n/=2)budget+=2;
    auto sort_range=[&](auto&& self,size_t first,size_t end,unsigned depth)->void{
        if(end-first<=16){
            for(size_t i=first+1;i<end;++i)
                for(size_t j=i;j>first && key(j)<key(j-1);--j)swap(rows[j-1],rows[j]);
            return;
        }
        ode_request::domain(depth>0,"species partition depth");
        const size_t last=end-1,mid=first+(last-first)/2;
        // The comparison sequence matters when two of the three match.
        order(first,mid);order(mid,last);order(first,mid);
        const auto pivot=key(mid);
        swap(rows[mid],rows[last-1]);
        size_t i=first,j=last-1;
        for(;;){
            do{++i;}while(key(i)<pivot);
            do{--j;}while(key(j)>pivot);
            if(i>=j)break;
            swap(rows[i],rows[j]);
        }
        swap(rows[i],rows[last-1]);
        self(self,first,i,depth-1);
        self(self,i+1,end,depth-1);
    };
    sort_range(sort_range,0,rows.size(),budget);
    return rows;
}

inline void order_repeated_hits(pair65::Side& side){
    vector<size_t> keys(side.raw.size(),0);
    size_t label=0;
    vector<vector<size_t>*> groups{nullptr};
    for(auto& [_,indices]:side.by_id){
        groups.push_back(&indices);
        ++label;
        for(auto i:indices)keys.at(i)=label;
        indices.clear();
    }
    for(auto i:species_permutation(keys))
        if(keys[i])groups[keys[i]]->push_back(i);
}
