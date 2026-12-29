"""Release the large worker's quadratic input planes after the final read.

The relative input is consumed when zi is created. Only the unconditioned
template projection is cached. Later cycles still apply the template to
their current pair state. The CPU job owns the original four zero planes.
"""


def prepare_inputs(files):
    """Build residue features before embedding, independently of storage retirement."""
    key = "core/model/large-medium/prediction.inc"
    source = files[key].decode()
    host = '''        f=upload(std::move(f),d);
        f.emplace("relp",host76::positions(job.fields).to(d));'''
    if source.count(host) != 1 or "DIRECT_REL " in source:
        raise ValueError("unexpected residue input path")
    device = r'''#ifdef ODE91_CUDA
        {
            // Only replace a bitwise positive-zero dummy. Nonzero data,
            // including negative zero, still takes the checked upload.
            auto& dist=f.at("template_distogram");
            const int64_t n=request.n;
            need(dist.is_cpu() && dist.is_contiguous() && !dist.requires_grad() &&
                 dist.scalar_type()==at::kFloat && dist.sizes().equals({4,n,n,39}),
                 "template source");
            if(at::count_nonzero(dist.view(at::kInt)).item<int64_t>()==0)
                dist=at::zeros(dist.sizes(),dist.options().device(d));
        }
        f=upload(std::move(f),d);
        {
            Weights position;
            for(auto k:{"asym_id","residue_index","token_index","entity_id","sym_id"})
                position.emplace(k,job.fields.at(k).to(d));
            auto relative=b77::relative(position);
            if(proof)need(at::equal(relative.cpu(),host76::positions(job.fields)),"relative projection input");
            need(f.emplace("relp",std::move(relative)).second,"duplicate relative input");
        }
        std::fprintf(stderr,"DIRECT_REL %u\n",seed);
#else
''' + host + "\n#endif"
    files[key] = source.replace(host, device).encode()


def apply(files):
    prepare_inputs(files)

    def edit(name, changes):
        key = "core/" + name
        text = files[key].decode()
        for old, new in changes:
            if text.count(old) != 1:
                raise ValueError((key, old, text.count(old)))
            text = text.replace(old, new)
        files[key] = text.encode()

    edit("model/large-medium/prediction.inc",[
        ("            auto r=ops.templates(w,f,z);", """            // The projected relative features live in zi from here on.
            // Keep the newly computed structural relative encoding independent.
            const bool first_template = !ops.dummy_projection.defined();
            if constexpr(std::string_view(worker_family)=="large"){
                if(first_template) need(f.erase("relp")==1,"relative input lifetime");
            }
            auto r=ops.templates(w,f,z);
            if constexpr(std::string_view(worker_family)=="large"){
                if(first_template){
                    need(ops.dummy_projection.defined() && !ops.reused_projection,
                         "template projection ownership");
                    // The next cycles only read the validated constant. Preserve
                    // the original CPU fields for the alias checks at retirement.
                    for(const char* key:{"template_distogram","template_unit_vector",
                                         "template_pseudo_beta_mask","template_backbone_frame_mask"}){
                        auto& field=f.at(key);
                        const auto& src=job.fields.at(key);
                        need(field.is_cuda() && src.is_cpu() && src.sizes().equals(field.sizes()) &&
                             field.scalar_type()==src.scalar_type(),"template input lifetime");
                        field=src;
                    }
                    at::accelerator::emptyCache();
                }
            }""")])
    edit("model/large/post92.inc",[
        ('        else if(f.contains(key))fields.emplace(key,f.at(key));',"""        else if(f.contains(key)){
            const auto& value_in_trunk=f.at(key);
            if(value_in_trunk.is_cpu())need(value_in_trunk.is_same(value),"retired template ownership");
            fields.emplace(key,value_in_trunk);
        }"""),
        ('    fields.emplace("relp",f.at("relp"));','    need(!f.contains("relp") && !fields.contains("relp"),"relative input retirement");')])
    edit("model/large/b109_expand.hpp",[
        ('        const auto& v=kv.second;',"""        const auto& v=kv.second;
        const bool dist=kv.first=="template_distogram",unit=kv.first=="template_unit_vector";
        if(dist || unit || kv.first=="template_pseudo_beta_mask" || kv.first=="template_backbone_frame_mask"){
            b66::D shape{4,n,n};
            if(dist || unit)shape.push_back(dist?39:3);
            need(v.defined() && v.is_cpu() && v.layout()==at::kStrided && v.is_contiguous() &&
                 v.scalar_type()==at::kFloat && v.sizes().equals(shape) && !v.requires_grad() &&
                 !v.is_inference() && !v.is_neg() && !v.is_conj(),"B109 retired template metadata");
            continue;
        }"""),
        ('f.size()==79 && !f.contains("structural_pair_attn_bias")','f.size()==78 && !f.contains("relp") && !f.contains("structural_pair_attn_bias")'),
        ('    tensor(f.at("relp"),{n,n,139},at::kFloat);\n',''),
        ('    need(out.erase("relp")==1,"drop residue relative alias");','    need(!out.contains("relp"),"structural relative encoding pending");')])
    edit("engine/large/retire.hpp",[
        ('trunk.size()==13 && residue.size()==79','trunk.size()==12 && residue.size()==78'),
        ('trunk.at("relp").is_same(residue.at("relp"))','!trunk.contains("relp") && !residue.contains("relp")'),
        ('residue.erase("relp")==1 && residue.erase("bond_mask")==1','residue.erase("bond_mask")==1')])

    edit("operators/large/a88_recycle.hpp", [
        ('        if constexpr(medium)z=zi+mm(normalize(z),"linear_no_bias_z_cycle");', """        if constexpr(medium) {
            // Each result owns its storage. Drop the previous pair once the
            // normalizer consumes it and drop the normalizer before the add.
            auto normalized=normalize(z);
            z=T{};
            auto update=mm(normalized,"linear_no_bias_z_cycle");
            normalized=T{};
            z=zi+update;
        }""")])
