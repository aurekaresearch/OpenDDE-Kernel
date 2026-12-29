#pragma once
#include <functional>
#include "partition.hpp"
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <string>
#include "collectives.hpp"

namespace ode_cp {
class Context {
    unsigned rank_ = 0, size_ = 1;
    Collectives api_;
    Collectives::Handle comm_ = nullptr;
    std::uint64_t exchanges_ = 0, valid_rows_ = 0, tm_ = 0, pt_ = 0;

    static unsigned id(const char *key) {
        const char *s = std::getenv(key);
        if (!s) throw std::invalid_argument("missing context identity");
        const char *end = s + std::char_traits<char>::length(s);
        unsigned value{};
        const auto parsed = std::from_chars(s, end, value);
        if (parsed.ec != std::errc{} || parsed.ptr != end)
            throw std::invalid_argument(key);
        return value;
    }
    void check(int result) {
        if (result != 0)
            throw std::runtime_error(std::string("context parallel: ") + api_.explain(result));
    }
public:
    Context() = default;
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    ~Context() {
        if (comm_) api_.abort_comm(comm_);
        release();
    }
    enum class Axis { Attention, Channels, Transition };
    unsigned size() const {return size_;}
    unsigned rank() const {return rank_;}
    bool active() const noexcept { return comm_ != nullptr; }
    void open() {
        const char *key = std::getenv("ODE_CP_SESSION");
        if (!key) {
            if (std::getenv("ODE_CP_RANK") || std::getenv("ODE_CP_WORLD"))
                throw std::invalid_argument("incomplete context group");
            return;
        }
        size_ = id("ODE_CP_WORLD");
        rank_ = id("ODE_CP_RANK");
        if (comm_ || (size_ != 2 && size_ != 4 && size_ != 8) || rank_ >= size_)
            throw std::invalid_argument("context rank");
        Collectives::Token uid{};
        if (std::string_view(key).size() != 2 * sizeof(uid))
            throw std::invalid_argument("context token size");
        for (std::size_t i = 0; i < sizeof(uid); ++i) {
            const auto src = key + 2*i;
            unsigned char byte{};
            const auto parsed = std::from_chars(src, src+2, byte, 16);
            if (parsed.ec != std::errc{} || parsed.ptr != src+2)
                throw std::invalid_argument("context token encoding");
            reinterpret_cast<unsigned char*>(&uid)[i] = byte;
        }
        api_.open();
        check(api_.init(&comm_, size_, uid, rank_));
    }
    Rows rows(std::size_t n) const { return partition(n, size_, rank_); }
    CUstream link_ = nullptr;
    CUevent ready_ = nullptr, done_ = nullptr;
    std::size_t splits_[3]{};
    static void driver(CUresult rc){
        if(rc!=CUDA_SUCCESS)throw std::runtime_error("context stream failure");
    }
    void release() noexcept {
        if (link_) cuStreamDestroy(link_);
        if (ready_) cuEventDestroy(ready_);
        if (done_) cuEventDestroy(done_);
        ready_ = done_ = nullptr;
        link_ = nullptr;
    }
    struct Band { std::size_t base, total; Rows local; };
    std::function<void()> resume_{};
    Axis axis_{};
    Band deferred_{};
    std::size_t resumed_[3]{};
    bool pending()const{return bool(resume_);}
    void reserve(Axis axis,Band band,std::function<void()> callback){
        if(pending() || !callback)throw std::runtime_error("context overlap reservation");
        axis_=axis;deferred_=band;resume_=std::move(callback);
    }
    template<class F> void bands(std::size_t n, std::size_t pitch, Axis axis, F visit){
        // TM projection and BMM must agree on the same packed channel order.
        // Splitting 128 local channels into 64 + 64 can change the BF16
        // batched GEMM result. Overlap only with at least 128 per band;
        // a smaller local shard (CP8) stays intact, with no padding.
        const auto unit=axis==Axis::Channels?128u:(axis==Axis::Transition?512u:1u);
        const std::size_t span=unit*size_;
        const std::size_t first = active() && n>=2*span && n*pitch >= (64ull<<20)
                                 ? n/(2*span)*span : 0;
        if(first){
            auto a=rows(first);
            visit(Band{0,first,a},true,false);
            auto b=rows(n-first);
            b.start+=first;
            visit(Band{first,n-first,b},false,true);
        }else visit(Band{0,n,rows(n)},false,false);
    }
    template<class F> void produce(void* base,std::size_t n,std::size_t pitch,Axis axis,F issue){
        std::size_t written=0;
        bands(n,pitch,axis,[&](Band band,bool first,bool last){
            // The first band is a multiple of world size. Pack both bands
            // densely on this rank, while output rows retain global offsets.
            if(written!=band.base/size_ || written+band.local.count>rows(n).count)
                throw std::runtime_error("CP band workspace extent");
            if(last && pending()){
                if(axis!=axis_ || band.base!=deferred_.base || band.total!=deferred_.total ||
                    band.local.start!=deferred_.local.start || band.local.count!=deferred_.local.count)
                    throw std::runtime_error("context producer mismatch");
                resume_();
                resume_=nullptr;
                ++resumed_[static_cast<int>(axis)];
            }
            if(band.local.count)issue(band.local,written);
            written+=band.local.count;
            if(!active())return;
            auto ptr=static_cast<unsigned char*>(base)+band.base*pitch;
            if(first){
                if(!link_){
                    driver(cuStreamCreate(&link_,CU_STREAM_NON_BLOCKING));
                    driver(cuEventCreate(&ready_,CU_EVENT_DISABLE_TIMING));
                    driver(cuEventCreate(&done_,CU_EVENT_DISABLE_TIMING));
                }
                driver(cuEventRecord(ready_,nullptr));
                driver(cuStreamWaitEvent(link_,ready_,0));
                exchange(ptr,band.total,pitch,link_);
                driver(cuEventRecord(done_,link_));
                ++splits_[static_cast<int>(axis)];
            }else{
                if(last)driver(cuStreamWaitEvent(nullptr,done_,0));
                exchange(ptr,band.total,pitch,nullptr);
            }
        });
        if (written!=rows(n).count || pending())throw std::runtime_error("CP incomplete band");
        if (!active()) return;
        if(axis==Axis::Attention){++exchanges_; valid_rows_+=written;}
        else if(axis==Axis::Channels)++tm_;
        else ++pt_;
    }

    void exchange(void *base,std::size_t n,std::size_t pitch,cudaStream_t stream) {
        if (size_ == 1) return;
        if (!comm_ || !base || !pitch || n > SIZE_MAX/pitch)
            throw std::invalid_argument("context row span");
        const Rows local = rows(n);
        auto *p = static_cast<unsigned char*>(base);
        if (n % size_ == 0) {
            check(api_.all_gather(p+local.start*pitch,p,local.count*pitch,Collectives::byte_type,comm_,stream));
        } else {
            check(api_.begin());
            int error = 0;
            for (unsigned peer=0; peer<size_; ++peer) {
                const auto part = partition(n, size_, peer);
                if (!part.count) continue;
                auto *src = p + part.start*pitch;
                const auto rc = api_.broadcast(src,src,part.count*pitch,Collectives::byte_type,peer,comm_,stream);
                if (rc != 0) { error = rc; break; }
            }
            const auto end = api_.end();
            check(error);
            check(end);
        }
    }
    void close(std::size_t steps, std::size_t n, bool projected) {
        if (!comm_) return;
        auto owned = rows(n);
        if (exchanges_ != steps || valid_rows_ != owned.count*steps)
            throw std::runtime_error("incomplete context coverage");
        const auto groups = projected ? steps : 0;
        if (tm_ != groups || pt_ != groups/2 * ((n*n+524287)/524288))
            throw std::runtime_error("incomplete context projections");
        std::fprintf(stderr,"CP_MATMUL rank=%u tm=%zu pt=%zu\n",rank_,std::size_t(tm_),std::size_t(pt_));
        std::fprintf(stderr,"CP_BANDS %zu %zu %zu\n",splits_[0],splits_[1],splits_[2]);
        for(unsigned i=0;i<3;++i){
            if(pending() || (projected && splits_[i]!=resumed_[i]))
                throw std::runtime_error("context projection coverage");
        }
        std::fprintf(stderr,"CP_RESUME %zu %zu %zu\n",resumed_[0],resumed_[1],resumed_[2]);
        std::fprintf(stderr,"CP_ROWS rank=%u world=%u n=%zu count=%zu steps=%zu\n",
                     rank_,size_,n,owned.count,steps);
        bands(n,n*1024,Axis::Attention,[&](Band b,bool,bool){
            std::fprintf(stderr,"CP_RANGE start=%zu count=%zu\n",b.local.start,b.local.count);
        });
        check(api_.destroy(comm_));
        comm_ = nullptr;
    }
};
}
