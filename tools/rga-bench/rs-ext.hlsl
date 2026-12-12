// The generic root signature of rs.hlsl plus root SRVs at t248, t249, t250 and t255 and root UAVs at u248, u249,
// u252 and u254 (all space1), for programs that bind those. With rs.hlsl, RGA fails such a program with
// "compute pipeline state creation failed". It uses 24 of the 64 DWORDs a root signature may have.
// It is not the root signature larp builds for a program at run time. Register counts measured with it
// compare two translations of the same program with each other; they are not the counts the driver
// reaches in game. Use the same file for both builds.
//
// rga_bench.py compiles it with: dxc -T rootsig_1_1 -E RS -Fo rs.bin rs-ext.hlsl   (run --rs extended)
#define RS "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED | SAMPLER_HEAP_DIRECTLY_INDEXED), CBV(b0), DescriptorTable(SRV(t128, space=1, numDescriptors=16)), SRV(t252, space=1), SRV(t253, space=1), DescriptorTable(Sampler(s0, numDescriptors=16)), SRV(t248, space=1), SRV(t249, space=1), SRV(t250, space=1), SRV(t255, space=1), UAV(u248, space=1), UAV(u249, space=1), UAV(u252, space=1), UAV(u254, space=1)"
