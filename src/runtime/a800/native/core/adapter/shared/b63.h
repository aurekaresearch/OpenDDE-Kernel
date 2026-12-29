/* B63 v1. Cdecl, CPU host only, in-process ABI. */
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define B63_API __attribute__((visibility("default")))
typedef struct b63_handle b63_handle;
typedef struct {
    char name[48], dtype[12];
    uint32_t rank;
    uint64_t dims[4], bytes;
    void *data;
    void *owner;
} b63_view;
typedef struct {
    uint64_t count,n,atoms,m,depth,py_draws,py_index,np_draws,owned_bytes,moved_bytes;
} b63_info;
/* Caller keeps arguments alive throughout this synchronous call. window=0 -> 75 fields;
   window=1 also creates d_lm/v_lm/pad_info. Nonzero status never returns a handle.
   Use immutable trusted files. JSON and paired/unpaired hash order is explicit. */
B63_API int b63_build(const char *root,const char *job,const char *json_sha,
    const char *pair_sha,const char *unpair_sha,uint32_t seed,
    const void *catalog,uint64_t catalog_size,uint32_t window,
    b63_handle **out,b63_info *info,char *error,uint64_t capacity);
/* get() borrows one view until close. Hold exactly one claim per independent consumer.
   retain while the handle is open, release once when the last alias of that claim dies.
   Close the handle exactly once after enumeration, never concurrently with get/retain.
   Never use a pointer after its last release. */
B63_API int b63_get(const b63_handle *handle,uint64_t index,b63_view *out);
B63_API void b63_retain(void *owner);
B63_API void b63_release(void *owner);
B63_API void b63_close(b63_handle *handle);
B63_API uint64_t b63_live_bytes(void);
B63_API uint64_t b63_live_fields(void);
#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
#include <string_view>
namespace b63 {
// Capacities are bytes. Only the two dense, zero-initialized planes can
// exceed the ordinary limit, and only at the exact per-job shape and dtype.
inline constexpr uint64_t allocation_limit(std::string_view name) {
    if(name=="template_distogram")return (uint64_t(INT32_MAX)/512)*4*39*sizeof(float);
    return uint64_t(name=="bond_mask" ? 2048 : 512)<<20;
}
inline bool valid_storage(const b63_info& info,const b63_view& v) {
    const std::string_view name(v.name);
    if(!v.bytes || v.bytes>allocation_limit(name))return false;
    if(name=="bond_mask")
        return info.atoms && info.atoms<=16384 && std::string_view(v.dtype)=="i8" &&
               v.rank==2 && v.dims[0]==info.atoms && v.dims[1]==info.atoms &&
               v.bytes==8*info.atoms*info.atoms;
    if(name=="template_distogram")
        return info.n && info.n<=allocation_limit(name)/624/info.n && std::string_view(v.dtype)=="f4" &&
               v.rank==4 && v.dims[0]==4 && v.dims[1]==info.n && v.dims[2]==info.n &&
               v.dims[3]==39 && v.bytes==4*4*info.n*info.n*39;
    return true;
}
}
#endif
