// Included before host serialization, outside the forward AMP scopes.
auto describe=[&](const Key& tag,const Weights& values){
    if(!proof)return;
    for(const auto& [key,t]:values){
        Key dims;
        for(auto size:t.sizes()){
            if(!dims.empty())dims+="x";
            dims+=std::to_string(size);
        }
        auto dt=t.scalar_type();
        need(dt==at::kFloat || dt==at::kLong || dt==at::kBool,"unrecognized output dtype");
        const char* kind=dt==at::kFloat?"float32":dt==at::kLong?"int64":"bool";
        auto signature=hash(t);
        std::cout<<tag<<" "<<key<<" "<<kind<<" "<<(dims.empty()?"scalar":dims)<<" "<<signature<<"\n";
    }
};
auto shape_outputs=b100::run(fields,coordinates);
need(shape_outputs.size()==7,"shape coverage");
describe("SHAPE",shape_outputs);
