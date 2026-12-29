#pragma once
#include <cstdlib>
#include <stdexcept>
#include <string_view>
namespace strict20 {
inline void policy(){
    const auto allow=[](const char* key, std::string_view expected){
        const char* value=std::getenv(key);
        if(value && expected!=value) throw std::invalid_argument(key);
    };
    allow("OPENDDE_RESEARCH_RECYCLES","10");
    allow("OPENDDE_KERNEL_P1_FUSED116","strict");
    for(auto key:{"OPENDDE_KERNEL_P1_SHORT36","OPENDDE_KERNEL_P1_ENERGY41",
                  "OPENDDE_KERNEL_P1_HEAD44","OPENDDE_KERNEL_P1_AUX57",
                  "OPENDDE_RESEARCH_MAIN76","OPENDDE_RESEARCH_RESIDUAL84",
                  "OPENDDE_RESEARCH_STOP72"})
        allow(key,"off");
}
}
