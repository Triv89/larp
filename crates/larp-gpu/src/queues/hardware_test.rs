//! The host's compute queue on this machine's adapter (`LARP_ASYNC_COMPUTE`,
//! [`super::async_compute`]): what the D3D12 debug layer says of each sync,
//! access and layout a barrier on a compute list may carry, and of the
//! legacy states the layer moves buffers and its own textures to; that
//! what the layer records into a compute list in their place
//! (`crate::barriers::compute_global`, `compute_texture`, the preludes'
//! read state) records, closes and runs on a compute queue to its fence; and
//! a busy loop on a compute queue, to watch the GPU engine counters with
//! (`engtype_Compute`).

use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::{Interface, s};

use crate::barriers;
use crate::host;

/// Set in the test binary run again by a test here: the debug layer is on
/// only in a process that made no device before it.
const CHILD: &str = "LARP_TEST_COMPUTE_QUEUE_CHILD";

/// Runs test `name` (this module's) again in a process of its own; false
/// in that process, where the test runs.
fn again_alone(name: &str) -> bool {
    if std::env::var_os(CHILD).is_some() {
        return false;
    }
    let out = std::process::Command::new(std::env::current_exe().expect("this test binary"))
        .args(["--exact", &format!("queues::hardware_test::{name}"), "--ignored", "--test-threads=1", "--nocapture"])
        .env(CHILD, "1")
        .output()
        .expect("the test binary started again");
    let said = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    eprintln!("{said}");
    // One test run: a name that matches none passes with 0.
    assert!(out.status.success() && said.contains("1 passed;"), "{said}");
    true
}

/// The debug layer's messages since the last call, and none kept.
fn messages(queue: &ID3D12InfoQueue) -> Vec<String> {
    let mut said = Vec::new();
    // SAFETY: plain queries of the debug layer's message store; each
    // message is read into a buffer of the size it asks for.
    unsafe {
        for i in 0..queue.GetNumStoredMessages() {
            let mut len = 0;
            if queue.GetMessage(i, None, &mut len).is_err() || len == 0 {
                continue;
            }
            let mut bytes = vec![0u64; len.div_ceil(8)];
            let message = bytes.as_mut_ptr().cast::<D3D12_MESSAGE>();
            if queue.GetMessage(i, Some(message), &mut len).is_ok() {
                let m = &*message;
                if m.Severity.0 <= D3D12_MESSAGE_SEVERITY_WARNING.0 {
                    said.push(std::ffi::CStr::from_ptr(m.pDescription.cast()).to_string_lossy().into_owned());
                }
            }
        }
        queue.ClearStoredMessages();
    }
    said
}

fn buffer(device: &ID3D12Device, heap: D3D12_HEAP_TYPE, bytes: u64, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        Format: DXGI_FORMAT_UNKNOWN,
        ..Default::default()
    };
    let mut made = None;
    // SAFETY: plain creation with live descriptions.
    unsafe {
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &desc,
                state,
                None,
                &mut made,
            )
            .expect("a buffer");
    }
    made.expect("a buffer")
}

fn texture(device: &ID3D12Device, format: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS) -> ID3D12Resource {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 64,
        Height: 64,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: flags,
        ..Default::default()
    };
    let mut made = None;
    // SAFETY: plain creation with live descriptions.
    unsafe {
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut made,
            )
            .expect("a texture");
    }
    made.expect("a texture")
}

/// A compute allocator and a list open on it.
fn compute_list(device: &ID3D12Device) -> (ID3D12CommandAllocator, ID3D12GraphicsCommandList7) {
    // SAFETY: plain creation.
    unsafe {
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).expect("an allocator");
        let list: ID3D12GraphicsCommandList7 =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &allocator, None).expect("a compute list");
        (allocator, list)
    }
}

fn global(sync: [u32; 2], access: [u32; 2]) -> D3D12_GLOBAL_BARRIER {
    D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC(sync[0] as i32),
        SyncAfter: D3D12_BARRIER_SYNC(sync[1] as i32),
        AccessBefore: D3D12_BARRIER_ACCESS(access[0] as i32),
        AccessAfter: D3D12_BARRIER_ACCESS(access[1] as i32),
    }
}

fn texture_barrier(resource: &ID3D12Resource, sync: [u32; 2], access: [u32; 2], layout: [u32; 2]) -> D3D12_TEXTURE_BARRIER {
    D3D12_TEXTURE_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC(sync[0] as i32),
        SyncAfter: D3D12_BARRIER_SYNC(sync[1] as i32),
        AccessBefore: D3D12_BARRIER_ACCESS(access[0] as i32),
        AccessAfter: D3D12_BARRIER_ACCESS(access[1] as i32),
        LayoutBefore: D3D12_BARRIER_LAYOUT(layout[0] as i32),
        LayoutAfter: D3D12_BARRIER_LAYOUT(layout[1] as i32),
        pResource: std::mem::ManuallyDrop::new(Some(resource.clone())),
        Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE { IndexOrFirstMipLevel: u32::MAX, ..Default::default() },
        Flags: D3D12_TEXTURE_BARRIER_FLAGS(0),
    }
}

fn record_globals(list: &ID3D12GraphicsCommandList7, globals: &[D3D12_GLOBAL_BARRIER]) {
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_GLOBAL,
        NumBarriers: globals.len() as u32,
        Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: globals.as_ptr() },
    };
    // SAFETY: an open list; the barriers outlive the call.
    unsafe { list.Barrier(&[group]) };
}

fn record_texture(list: &ID3D12GraphicsCommandList7, barrier: D3D12_TEXTURE_BARRIER) {
    let barrier = [barrier];
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_TEXTURE,
        NumBarriers: 1,
        Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: barrier.as_ptr() },
    };
    // SAFETY: an open list; the barrier and its texture outlive the call.
    unsafe { list.Barrier(&[group]) };
    let [barrier] = barrier;
    drop(std::mem::ManuallyDrop::into_inner(barrier.pResource));
}

/// Records `record` into a new compute list and closes it: what the debug
/// layer says (nothing where the list takes it).
fn refusals(device: &ID3D12Device, queue: &ID3D12InfoQueue, record: impl FnOnce(&ID3D12GraphicsCommandList7)) -> Vec<String> {
    let (_allocator, list) = compute_list(device);
    messages(queue);
    record(&list);
    // SAFETY: an open list.
    let closed = unsafe { list.Close() };
    let mut said = messages(queue);
    if let Err(e) = closed {
        said.push(format!("Close: {e}"));
    }
    said
}

/// Runs `list` on `queue` and waits for it (10 s at most): whether it ran.
fn ran(queue: &ID3D12CommandQueue, fence: &ID3D12Fence, value: u64, list: &ID3D12GraphicsCommandList7) -> bool {
    // SAFETY: a closed list on its queue; a fence of ours.
    unsafe {
        queue.ExecuteCommandLists(&[Some(list.cast().expect("a command list"))]);
        queue.Signal(fence, value).expect("a signal");
        let event = CreateEventW(None, false, false, None).expect("an event");
        fence.SetEventOnCompletion(value, event).expect("a wait");
        let waited = WaitForSingleObject(event, 10_000);
        CloseHandle(event).expect("the event closed");
        waited == WAIT_OBJECT_0
    }
}

const SYNCS: [(u32, &str); 18] = [
    (0x1, "ALL"),
    (0x2, "DRAW"),
    (0x4, "INDEX_INPUT"),
    (0x8, "VERTEX_SHADING"),
    (0x10, "PIXEL_SHADING"),
    (0x20, "DEPTH_STENCIL"),
    (0x40, "RENDER_TARGET"),
    (0x80, "COMPUTE_SHADING"),
    (0x100, "RAYTRACING"),
    (0x200, "COPY"),
    (0x400, "RESOLVE"),
    (0x800, "EXECUTE_INDIRECT"),
    (0x1000, "ALL_SHADING"),
    (0x2000, "NON_PIXEL_SHADING"),
    (0x4000, "EMIT_RTAS_POSTBUILD_INFO"),
    (0x8000, "CLEAR_UNORDERED_ACCESS_VIEW"),
    (0x80_0000, "BUILD_RTAS"),
    (0x100_0000, "COPY_RTAS"),
];

const ACCESSES: [(u32, &str); 17] = [
    (0x1, "VERTEX_BUFFER"),
    (0x2, "CONSTANT_BUFFER"),
    (0x4, "INDEX_BUFFER"),
    (0x8, "RENDER_TARGET"),
    (0x10, "UNORDERED_ACCESS"),
    (0x20, "DEPTH_STENCIL_WRITE"),
    (0x40, "DEPTH_STENCIL_READ"),
    (0x80, "SHADER_RESOURCE"),
    (0x100, "STREAM_OUTPUT"),
    (0x200, "INDIRECT_ARGUMENT"),
    (0x400, "COPY_DEST"),
    (0x800, "COPY_SOURCE"),
    (0x1000, "RESOLVE_DEST"),
    (0x2000, "RESOLVE_SOURCE"),
    (0x4000, "RTAS_READ"),
    (0x8000, "RTAS_WRITE"),
    (0x10000, "SHADING_RATE_SOURCE"),
];

/// Layouts and whether a depth texture is the one to try them on.
const LAYOUTS: [(u32, &str, bool); 23] = [
    (0, "COMMON", false),
    (1, "GENERIC_READ", false),
    (2, "RENDER_TARGET", false),
    (3, "UNORDERED_ACCESS", false),
    (4, "DEPTH_STENCIL_WRITE", true),
    (5, "DEPTH_STENCIL_READ", true),
    (6, "SHADER_RESOURCE", false),
    (7, "COPY_SOURCE", false),
    (8, "COPY_DEST", false),
    (9, "RESOLVE_SOURCE", false),
    (10, "RESOLVE_DEST", false),
    (18, "DIRECT_QUEUE_COMMON", false),
    (19, "DIRECT_QUEUE_GENERIC_READ", false),
    (20, "DIRECT_QUEUE_UNORDERED_ACCESS", false),
    (21, "DIRECT_QUEUE_SHADER_RESOURCE", false),
    (22, "DIRECT_QUEUE_COPY_SOURCE", false),
    (23, "DIRECT_QUEUE_COPY_DEST", false),
    (24, "COMPUTE_QUEUE_COMMON", false),
    (25, "COMPUTE_QUEUE_GENERIC_READ", false),
    (26, "COMPUTE_QUEUE_UNORDERED_ACCESS", false),
    (27, "COMPUTE_QUEUE_SHADER_RESOURCE", false),
    (28, "COMPUTE_QUEUE_COPY_SOURCE", false),
    (29, "COMPUTE_QUEUE_COPY_DEST", false),
];

#[test]
#[ignore = "requires native Windows D3D12, a hardware adapter and the debug layer (Graphics Tools)"]
fn a_compute_list_takes_what_the_layer_records_into_one() {
    if again_alone("a_compute_list_takes_what_the_layer_records_into_one") {
        return;
    }
    assert!(!host::on_wine(), "the debug layer of native Windows D3D12");
    // SAFETY: plain D3D12 calls on objects made here.
    let (device, queue) = unsafe {
        let mut debug: Option<ID3D12Debug> = None;
        D3D12GetDebugInterface(&mut debug).expect("the debug layer");
        debug.expect("the debug layer").EnableDebugLayer();
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).expect("a device");
        let device = device.expect("a device");
        let queue: ID3D12InfoQueue = device.cast().expect("the debug layer's messages");
        (device, queue)
    };
    let mut wrong = Vec::new();

    // Each sync bit alone, both sides of a global barrier (with any access,
    // or the one access CLEAR_UNORDERED_ACCESS_VIEW goes with).
    for (bit, name) in SYNCS {
        let access = if bit == 0x8000 { [0x10, 0x10] } else { [0, 0] };
        let said = refusals(&device, &queue, |l| record_globals(l, &[global([bit, bit], access)]));
        let ours = barriers::compute_sync(bit);
        eprintln!("sync {name}: {} (ours: {ours:#x})", said.first().map_or("taken", String::as_str));
        if ours == bit && !said.is_empty() {
            wrong.push(format!("sync {name} kept on a compute list, which refuses it: {said:?}"));
        }
        let mapped = refusals(&device, &queue, |l| record_globals(l, &[global([ours, ours], access)]));
        if !mapped.is_empty() {
            wrong.push(format!("sync {name} as ours ({ours:#x}) refused: {mapped:?}"));
        }
    }
    // Each access bit alone, both sides (sync: every stage of the queue).
    for (bit, name) in ACCESSES {
        let said = refusals(&device, &queue, |l| record_globals(l, &[global([0x1, 0x1], [bit, bit])]));
        let ours = barriers::compute_access(bit);
        eprintln!("access {name}: {} (ours: {ours:#x})", said.first().map_or("taken", String::as_str));
        if ours == bit && !said.is_empty() {
            wrong.push(format!("access {name} kept on a compute list, which refuses it: {said:?}"));
        }
    }
    // Each layout, entered from UNDEFINED with no access on either side.
    let color = texture(
        &device,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    );
    let depth = texture(&device, DXGI_FORMAT_D32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    const NO_ACCESS: u32 = 0x8000_0000;
    for (layout, name, on_depth) in LAYOUTS {
        let t = if on_depth { &depth } else { &color };
        let said = refusals(&device, &queue, |l| {
            record_texture(l, texture_barrier(t, [0, 0], [NO_ACCESS, NO_ACCESS], [u32::MAX, layout]));
        });
        let ours = barriers::compute_layout(layout);
        eprintln!("layout {name}: {} (ours: {})", said.first().map_or("taken", String::as_str), if ours { "kept" } else { "refused" });
        if ours && !said.is_empty() {
            wrong.push(format!("layout {name} kept on a compute list, which refuses it: {said:?}"));
        }
    }
    // Legacy states a buffer is moved to on a compute list: the preludes'
    // read state, and those the layer's own textures rest in.
    let target = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON);
    for (state, name) in [
        (host::COMPUTE_READ, "the preludes' compute read state"),
        (D3D12_RESOURCE_STATE_GENERIC_READ, "GENERIC_READ"),
        (D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, "NON_PIXEL_SHADER_RESOURCE"),
        (D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, "PIXEL_SHADER_RESOURCE"),
    ] {
        let said = refusals(&device, &queue, |l| {
            // SAFETY: an open list and a live buffer.
            unsafe {
                l.ResourceBarrier(&[host::transition(&target, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
                l.ResourceBarrier(&[host::transition(&target, D3D12_RESOURCE_STATE_COPY_DEST, state)]);
            }
        });
        eprintln!("legacy COPY_DEST to {name}: {}", said.first().map_or("taken", String::as_str));
        if state == host::COMPUTE_READ && !said.is_empty() {
            wrong.push(format!("the preludes' compute read state refused: {said:?}"));
        }
        if !barriers::legacy_on_compute(state.0 as u32) && said.is_empty() {
            eprintln!("  (taken, though the layer refuses it on a compute list)");
        }
    }

    // What the layer records into a compute list in place of the title's
    // and its own: run on a compute queue to its fence.
    // SAFETY: plain D3D12 calls on objects made here; every resource lives
    // until the fence is reached.
    unsafe {
        let compute: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default() })
            .expect("a compute queue");
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("a fence");
        let stamps: ID3D12QueryHeap = {
            let mut heap: Option<ID3D12QueryHeap> = None;
            device
                .CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2, NodeMask: 0 }, &mut heap)
                .expect("a timestamp heap");
            heap.expect("a timestamp heap")
        };
        let back = buffer(&device, D3D12_HEAP_TYPE_READBACK, 16, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        let upload = buffer(&device, D3D12_HEAP_TYPE_UPLOAD, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        let fill = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON);
        let written =
            buffer(&device, D3D12_HEAP_TYPE_DEFAULT, 256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        let root = host::root_signature_from_params(&device, &[host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0)])
            .expect("a root signature");
        let code = host::compile(BUSY, s!("main"), s!("cs_5_1")).expect("the shader compiled");
        let pipeline: ID3D12PipelineState = device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })
            .expect("a compute pipeline");
        let (_allocator, list) = compute_list(&device);
        messages(&queue);
        list.EndQuery(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0);
        // A prelude: a copy into a buffer in the common state, then the
        // compute read state.
        list.CopyBufferRegion(&fill, 0, &upload, 0, 256);
        list.ResourceBarrier(&[host::transition(&fill, D3D12_RESOURCE_STATE_COPY_DEST, host::COMPUTE_READ)]);
        // A title barrier with graphics stages and accesses, as the layer
        // passes it on a compute list.
        let title = barriers::compute_global(barriers::Global {
            sync: [0x10 | 0x80, 0x1000],
            access: [0x80 | 0x8, 0x10],
        });
        record_globals(&list, &[global(title.sync, title.access)]);
        // The layer's waits, and the title's wait for earlier work.
        for g in [
            barriers::Global { sync: [0x1, 0x200], access: [0, 0] },
            barriers::Global { sync: [0x200, 0x1], access: [0x800 | 0x400, 0] },
            barriers::FULL,
        ] {
            let g = barriers::compute_global(g);
            record_globals(&list, &[global(g.sync, g.access)]);
        }
        // A texture's bracket for a copy back (`crate::barriers::around`:
        // SYNC_ALL_SHADING for a shader read), as the layer passes it.
        record_texture(&list, texture_barrier(&color, [0, 0x80], [NO_ACCESS, 0x10], [u32::MAX, 3]));
        for (layout, access, sync) in [(7, 0x800, 0x200), (6, 0x80, 0x1000), (3, 0x10, 0x80)] {
            let sync = barriers::compute_sync(sync);
            record_texture(&list, texture_barrier(&color, [0x1, sync], [0, access], [3, layout]));
            record_texture(&list, texture_barrier(&color, [sync, 0x1], [access, 0], [layout, 3]));
        }
        list.SetComputeRootSignature(&root);
        list.SetPipelineState(&pipeline);
        list.SetComputeRootUnorderedAccessView(0, written.GetGPUVirtualAddress());
        list.Dispatch(1, 1, 1);
        list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() }]);
        list.EndQuery(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 1);
        list.ResolveQueryData(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &back, 0);
        let closed = list.Close();
        let recorded = messages(&queue);
        if closed.is_err() || !recorded.is_empty() {
            wrong.push(format!("the layer's compute list: close {closed:?}, {recorded:?}"));
        } else {
            let done = ran(&compute, &fence, 1, &list);
            let removed = device.GetDeviceRemovedReason();
            let run = messages(&queue);
            let mut mapped = std::ptr::null_mut();
            back.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 16 }), Some(&mut mapped)).expect("the timestamps mapped");
            let [start, end] = mapped.cast::<[u64; 2]>().read_unaligned();
            back.Unmap(0, Some(&D3D12_RANGE::default()));
            let hz = compute.GetTimestampFrequency().unwrap_or(0);
            eprintln!(
                "the layer's compute list on a compute queue: ran {done}, device {removed:?}, timestamps {start} to {end} ({hz} Hz), {run:?}"
            );
            if !done || removed.is_err() || !run.is_empty() || end <= start {
                wrong.push(format!("the layer's compute list on a compute queue: ran {done}, {removed:?}, {start}..{end}, {run:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A shader that keeps the card busy: a long integer loop per thread.
const BUSY: &str = "
RWByteAddressBuffer output : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint v = id.x;
    [loop] for (uint i = 0; i < 16384; i++) {
        v = v * 1664525u + 1013904223u;
    }
    output.Store(4 * (id.x & 63), v);
}
";

/// The positive control for the compute engine: dispatches on a compute
/// queue for `LARP_TEST_BUSY_SECONDS` (10 by default) while the GPU engine
/// counters are read from outside, e.g.
/// `Get-Counter '\GPU Engine(pid_<PID>*)\Utilization Percentage'`
/// (`engtype_Compute` moves). `LARP_TEST_BUSY_QUEUE=direct` runs the same
/// on a direct queue, as the compute host queue is without
/// `LARP_ASYNC_COMPUTE` (`engtype_3D` moves).
#[test]
#[ignore = "requires a D3D12 hardware adapter; run by hand, watch the GPU engine counters"]
fn a_compute_queue_keeps_the_compute_engine_busy() {
    let seconds: u64 = std::env::var("LARP_TEST_BUSY_SECONDS").ok().and_then(|s| s.trim().parse().ok()).unwrap_or(10);
    // SAFETY: plain D3D12 calls on objects made here; every resource lives
    // until the last fence is reached.
    unsafe {
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).expect("a device");
        let device = device.expect("a device");
        let direct = std::env::var("LARP_TEST_BUSY_QUEUE").is_ok_and(|q| q.trim().eq_ignore_ascii_case("direct"));
        let kind = if direct { D3D12_COMMAND_LIST_TYPE_DIRECT } else { D3D12_COMMAND_LIST_TYPE_COMPUTE };
        let compute: ID3D12CommandQueue =
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: kind, ..Default::default() }).expect("a queue");
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("a fence");
        let written =
            buffer(&device, D3D12_HEAP_TYPE_DEFAULT, 256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        let root = host::root_signature_from_params(&device, &[host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0)])
            .expect("a root signature");
        let code = host::compile(BUSY, s!("main"), s!("cs_5_1")).expect("the shader compiled");
        let pipeline: ID3D12PipelineState = device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })
            .expect("a compute pipeline");
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind).expect("an allocator");
        let list: ID3D12GraphicsCommandList7 = device.CreateCommandList(0, kind, &allocator, None).expect("a list");
        list.SetComputeRootSignature(&root);
        list.SetPipelineState(&pipeline);
        list.SetComputeRootUnorderedAccessView(0, written.GetGPUVirtualAddress());
        for _ in 0..16 {
            list.Dispatch(4096, 1, 1);
            list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() }]);
        }
        list.Close().expect("the list closed");
        let queue = if direct { "direct" } else { "compute" };
        eprintln!("busy on a {queue} queue for {seconds} s: process {}", std::process::id());
        let started = std::time::Instant::now();
        let mut value = 0;
        while started.elapsed().as_secs() < seconds {
            value += 1;
            assert!(ran(&compute, &fence, value, &list), "a busy list did not finish in 10 s");
        }
        device.GetDeviceRemovedReason().expect("the device kept");
        eprintln!("{value} lists in {:.1} s", started.elapsed().as_secs_f64());
    }
}
