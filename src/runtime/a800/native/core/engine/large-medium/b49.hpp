#pragma once
#include <b48.hpp>
#include <functional>
#include <map>
#include <string_view>

// Native preflight only. No dlopen, launch, JIT, CUDA calls or package import.
namespace b49 {
using b48::U;
struct Target {
    unsigned sm=0, warp=0, max_threads=0, optin_bytes=0;
};
struct Recipe {
    unsigned index;
    std::string_view name,types,constants; // dynamic slots B=*bf16 F=*fp32 i=i32 f=fp32
    unsigned align16,omitted,warps,stages; // masks by slot; omitted slots still passed
    U offset,size;
    unsigned shared,arg_bytes;
    std::string_view key,source,sha;
    U debug_begin=0,debug_end=0;
    std::string_view except_line={};
};
// Fields emitted by W verify_objects.py into the trusted per-build pair_images.inc.
struct Record {
    unsigned index;
    std::string_view name,sha;
    U length;
    unsigned threads,shared;
    std::vector<std::pair<unsigned,unsigned>> slots;
};
struct Arg {
    char kind; // g = hidden eight-byte scratch pointer; value=0 for both
    unsigned offset;
    U value;
    std::string view;
    bool operator==(const Arg&)const=default;
};
enum class Kind { exact,missing,blas,zero,add,delegated };
struct Step {
    unsigned op=0;
    std::string label,member;
    Kind kind=Kind::delegated;
    b48::Dims grid;
    std::vector<Arg> args;
    std::string types,constants;
    unsigned align16=0,omitted=0,warps=0,stages=0;
    int index=-1; // -1 external, >=52 missing unless a verified supplement is present
    std::vector<unsigned char> params; // packed CU_LAUNCH_PARAM_BUFFER for exact only
    bool operator==(const Step&)const=default;
};
using Steps=std::vector<Step>;
class Library {
    std::map<unsigned,std::string> binaries;
    void insert(const Recipe&,std::string_view expected,std::string_view bytes);
public:
#ifndef B49_NO_ARCHIVE
    // Contents of the pinned .py file as DATA. Exact source, archive and ELF hashes.
    explicit Library(std::string_view object_source);
#endif
    // Validate only TM and PT, leave other records to their respective loaders.
    Library(const std::vector<Record>& trusted,const std::function<std::string(unsigned)>& load);
    // Build owner supplies the compiler key, source hash and full digest from
    // the *trusted current build manifest*, not calculated from untrusted input.
    // Only absent 52..60 accepted. Immutable once bound. Finish before sharing.
    void bind(unsigned index,std::string_view key,std::string_view source,
              std::string_view per_build_expected_sha,std::string_view actual_elf);
    const Recipe& recipe(unsigned index) const;
    std::string_view image(unsigned index) const &;
    std::string_view image(unsigned) const &&=delete;
    Steps resolve(const b48::Plan&,const b48::Route&,const std::vector<b48::Region>&,Target) const;
    // Reject mutations and any holes before dispatch. Does NOT implement external steps.
    void require(const Steps&,const b48::Plan&,const b48::Route&,
                 const std::vector<b48::Region>&,Target) const;
};
}
