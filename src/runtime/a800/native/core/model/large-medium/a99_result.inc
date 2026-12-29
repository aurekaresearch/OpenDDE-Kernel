// This branch must consume the original residue features and states. The 191
// structural states are restricted to refinement and diffusion.
{
#ifdef ODE91_CUDA
    try {
        owner->assert_owner();
        clock304.mark("confidence");
        auto predictions=confidence.run(fields,embedded,s,z,coordinates,*head_driver);
        head_driver->complete((ordinal+1));
#else
        auto predictions=b80::run(heads,fields,embedded,s,z,coordinates);
#endif
        clock304.mark("score");
        need(predictions.size()==5,"prediction head count");
        for(const auto& [k,t]:predictions){
            need(at::isfinite(t).all().item<bool>(),"nonfinite head");
            if(proof)std::cout<<"PRED "<<k<<" "<<hash(t)<<"\n";
        }
        predictions.emplace("coordinate",coordinates);
#include "a100.inc"
#ifdef ODE91_CUDA
        auto result=p21output::score(fields,predictions);
#else
        auto result=b81::run(fields,predictions,10);
#endif
        clock304.mark("writer");
        if(proof)for(size_t i=0;i<5;++i){
            const auto& summary=result.summary_confidence.at(i);
            const auto& full=result.full_data.at(i);
            need(summary.size()==16 && full.size()==9,"score schema");
            describe("SUMMARY "+std::to_string(i),summary);
            describe("FULL "+std::to_string(i),full);
        }
        p21output::save(job,argv[11],argv[12],seed,result);
        need(state(d)==before,"confidence advanced generator");
        std::cout<<"OUTPUT "<<seed<<" 5 5 5"<<std::endl;
#ifdef ODE91_CUDA
    }catch(...){a96::fatal();}
#endif
}
