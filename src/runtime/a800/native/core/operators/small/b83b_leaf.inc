// Static SM80 PTX. Only four elementwise operations in the B83 private slot.
// The numeric fill uses cuMemsetD16Async(0x3f80). No disk PTX source or NVRTC.
R"ptx(.version 7.0
.target sm_80
.address_size 64

.visible .entry b83_leaf(
    .param .u64 dst, .param .u64 src, .param .u32 n, .param .u32 mode
) {
    .reg .pred %p<2>;
    .reg .b16 %h;
    .reg .b32 %r<9>;
    .reg .b64 %d<7>;
    .reg .f32 %f<2>;
    ld.param.u64 %d0, [dst];
    ld.param.u64 %d1, [src];
    ld.param.u32 %r0, [n];
    ld.param.u32 %r1, [mode];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra DONE;
    mul.wide.u32 %d2, %r5, 2;
    add.u64 %d3, %d0, %d2;
    setp.eq.u32 %p0, %r1, 0;
    @%p0 bra CAST;
    add.u64 %d4, %d1, %d2;
    ld.global.u16 %r6, [%d4];
    shl.b32 %r7, %r6, 16;
    mov.b32 %f0, %r7;
    setp.eq.u32 %p0, %r1, 3;
    @%p0 bra NONZERO;
    setp.eq.u32 %p1, %r1, 1;
    @%p1 sub.rn.f32 %f1, %f0, 0f3f800000;
    @!%p1 mul.rn.f32 %f1, %f0, 0f4e6e6b28;
    bra STORE;
CAST:
    mul.wide.u32 %d5, %r5, 4;
    add.u64 %d4, %d1, %d5;
    ld.global.f32 %f1, [%d4];
STORE:
    cvt.rn.bf16.f32 %h, %f1;
    st.global.b16 [%d3], %h;
    bra DONE;
NONZERO:
    setp.neu.f32 %p1, %f0, 0f00000000;
    selp.u32 %r8, 1, 0, %p1;
    cvt.u64.u32 %d6, %r5;
    add.u64 %d3, %d0, %d6;
    st.global.u8 [%d3], %r8;
DONE:
    ret;
}
)ptx"
