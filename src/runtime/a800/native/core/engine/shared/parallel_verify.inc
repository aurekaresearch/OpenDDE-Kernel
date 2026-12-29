// Inside the immutable mapped release. The futures are always joined before
// munmap, including failure of the parser and partial thread creation.
    std::shared_future<void> identity;
    void verify_pieces() {
        const auto v=data;
        constexpr size_t width=32ull<<20;
        static constexpr View chunks[]={
#include "chunk_sha.inc"
        };
        constexpr size_t count=std::size(chunks);
        static_assert(count==(2043703343ull+width-1)/width);
        constexpr size_t workers=6;
        const auto part=[v](size_t lane){
            for(size_t i=lane;i<count;i+=workers){
                const size_t pos=i*width;
                ok(sha(v.substr(pos,width))==chunks[i],"checkpoint extent");
            }
        };
        // All extents, in their registered locations, pass before parsing.
        // Keep the original monolithic verification within the measured job.
        identity=std::async(std::launch::async,[v]{
            ok(sha(v)=="7befb64c6007abc3c76bad105e9bb9ab44130eab937e82b85d4f65d4662fe492","release");
        }).share();
        std::array<std::future<void>,workers-1> parts;
        for(size_t i=1;i<workers;++i)parts[i-1]=std::async(std::launch::async,part,i);
        part(0);
        for(auto& task:parts)task.get();
    }
