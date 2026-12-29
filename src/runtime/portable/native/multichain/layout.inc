// In b59. Stock assigns asym_id in input order, entity_id by sorted
// decimal label, mol_id by sorted chain ID, and entity_mol_id by the
// first molecule of each entity. These are four distinct index spaces.
inline size_t copies_of(const b57::Json& p){
    const auto& item=p.at("count");
    size_t count=0;
    const char *s=item.value.data(), *end=s+item.value.size();
    const auto result=from_chars(s,end,count);
    check(item.kind=='i' && result.ec==errc{} && result.ptr==end && count &&
          item.value==to_string(count),"invalid protein count");
    // Every supported protein has at least 5 residues. Check before
    // expanding a potentially hostile count into a vector of chains.
    ode_request::domain(count<=size_t(INT32_MAX)/5,"protein count");
    return count;
}

inline string next_label(size_t i){
    string s;
    do{ --i; s+=char('A'+i%26); i/=26; }while(i);
    reverse(s.begin(),s.end());
    return s;
}

struct Layout {
    string sequence;
    vector<string> names;
    L residue,asym,entity,sym;
    vector<b57::Job> jobs;
    vector<size_t> source, copies;
    vector<I> molecule, mol_entity;

    explicit Layout(const b57::Json& doc){
        const auto& seqs=doc.only().at("sequences");
        check(seqs.kind=='[' && !seqs.arr.empty(),"entity count");
        unordered_set<string> used;
        size_t n=0;
        map<string,I> label_rank;
        for(const auto& e:seqs.arr){
            const auto& p=e.at("proteinChain");
            const size_t count=copies_of(p);
            const auto& query=p.at("sequence").value;
            check(query.size()>4 && p.at("sequence").kind=='"',"query length");
            ode_request::domain(count<=(size_t(INT32_MAX)-n)/query.size(),"chain expansion");
            n+=count*query.size();
            ode_request::domain(ode_request::residue_capacity(n),"pair index extent");
            copies.push_back(count);
            label_rank.emplace(to_string(copies.size()),0);
            if(p.obj.contains("id")){
                const auto& ids=p.at("id");
                check(ids.kind=='[' && ids.arr.size()==count,"copy count");
                for(const auto& v:ids.arr){
                    const auto tag=v.str();
                    ode_request::domain(tag.size()<=16 &&
                        tag.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789")==string::npos,
                        "unsupported chain identifier");
                    check(used.insert(tag).second,"duplicate chain identifier");
                }
            }
        }
        I rank=0;
        for(auto& [_,r]:label_rank)r=rank++;
        size_t next=1;
        auto one=doc;
        auto& single=one.arr.at(0).obj.at("sequences").arr;
        single.resize(1);
        map<string,size_t> by_name;
        for(size_t i=0;i<seqs.arr.size();++i){
            single[0]=seqs.arr[i];
            auto& fields=single[0].obj.at("proteinChain").obj;
            // Retain strict per-entity validation. Copy IDs were checked above.
            fields.at("count").value="1";
            fields.erase("id");
            const auto& job=jobs.emplace_back(one);
            const auto& p=seqs.arr[i].at("proteinChain");
            for(size_t copy=0;copy<copies[i];++copy){
                string tag;
                if(p.obj.contains("id"))tag=p.at("id").arr.at(copy).str();
                else do{tag=next_label(next++);}while(!used.insert(tag).second);
                check(by_name.emplace(tag,names.size()).second,"duplicate chain");
                const I id=label_rank.at(to_string(i+1));
                sequence+=job.query;
                for(size_t k=0;k<job.query.size();++k){
                    residue.push_back(k+1);asym.push_back(names.size());
                    entity.push_back(id);sym.push_back(copy);
                }
                names.push_back(tag);source.push_back(i);
            }
        }
        molecule.resize(names.size());mol_entity.resize(names.size());
        map<size_t,I> groups;
        I mol=0;
        for(const auto& [_,chain]:by_name){
            molecule[chain]=mol++;
            mol_entity[chain]=groups.emplace(source.at(chain),I(groups.size())).first->second;
        }
    }
    bool start(size_t t)const{return residue[t]==1;}
    bool last(size_t t)const{return t+1==sequence.size()||start(t+1);}
};
