// A generic root signature for offline RGA runs of translated programs: a CBV at b0, an SRV table at
// t128 space1, root SRVs at t252 and t253 space1, a sampler table, both heaps directly indexed.
// It is not the root signature larp builds for a program at run time. Register counts measured with it
// compare two translations of the same program with each other; they are not the counts the driver
// reaches in game.
//
// rga_bench.py compiles it with: dxc -T rootsig_1_1 -E RS -Fo rs.bin rs.hlsl
#define RS "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED | SAMPLER_HEAP_DIRECTLY_INDEXED), CBV(b0), DescriptorTable(SRV(t128, space=1, numDescriptors=16)), SRV(t252, space=1), SRV(t253, space=1), DescriptorTable(Sampler(s0, numDescriptors=16))"
