#import <Metal/Metal.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#import <Foundation/Foundation.h>
#include "ps4/metal_backend.hpp"
#include "ps4/debug/capture.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <chrono>
#include <deque>
#include <dlfcn.h>
#include <string>
#include <set>
#include <tuple>

namespace {
std::atomic<double> g_last_frame_gpu_ms{0.0};
} // namespace

namespace ps4 {

struct MetalBackend::Impl {
    id<MTLDevice> device{nil};
    id<MTLCommandQueue> command_queue{nil};
    id<MTLTexture> framebuffer{nil};
    id<MTLCommandBuffer> active_command_buffer{nil};
    id<MTLRenderCommandEncoder> active_render_encoder{nil};
    id<MTLComputeCommandEncoder> active_compute_encoder{nil};
    id<MTLCommandBuffer> last_submitted_command_buffer{nil};
    u64 submitted_frames{0};

    // Transient allocations: bytes the open command buffer keeps alive, and
    // the command buffers committed early (split) that the GPU has not
    // finished, with what each keeps alive. Without a split, a stretch of
    // off-screen work between two flips (inFAMOUS Second Son's loading: mip
    // chains, cube maps, multi-second frames) held every per-draw buffer of
    // the stretch at once: ~60,000 Metal buffers, 3.7 GB, and the Mac swapped.
    static constexpr u64 kSplitBytes = 64ull << 20;
    static constexpr u64 kHardSplitBytes = 256ull << 20;
    static constexpr u64 kMaxInFlightBytes = 256ull << 20;
    u64 transient_bytes{0};
    std::map<std::string, u64> end_reasons;   // caller that ended a pass -> count (PS4_FLIP_STATS)
    u64 passes_this_frame{0};       // render passes opened (PS4_FLIP_STATS)
    u64 pass_bytes_this_frame{0};   // their attachment bytes

    // Transient upload memory (transient_alloc): large shared buffers handed
    // out in slices. The chunks the open command buffer uses travel with it
    // when it is committed and come back to `free_chunks` once the GPU has
    // finished it. Per-draw snapshots used to be a std::vector copy plus a
    // newBufferWithBytes copy each: three passes over the data and a fresh
    // allocation per draw, ~80% of the guest render thread in inFAMOUS.
    struct Chunk {
        id<MTLBuffer> buf{nil};
        u64 size{0};
        u64 used{0};
    };
    static constexpr u64 kChunkBytes = 32ull << 20;
    static constexpr usize kMaxFreeChunks = 8;
    std::vector<Chunk> active_chunks;
    std::vector<Chunk> free_chunks;

    // Guest snapshot region (guest_snapshot_alloc): a reserved range of guest
    // address space, in kChunkBytes chunks with the same lifetime rules.
    struct GuestChunk {
        u64 base{0};
        u64 used{0};
    };
    std::vector<GuestChunk> active_guest;
    std::vector<GuestChunk> free_guest;

    struct InFlight {
        id<MTLCommandBuffer> cb{nil};
        u64 bytes{0};
        std::vector<Chunk> chunks;
        std::vector<GuestChunk> guest_chunks;
    };
    std::deque<InFlight> in_flight;
    u64 in_flight_bytes{0};
    // Bumped whenever the open command buffer is committed: snapshots taken
    // for an earlier epoch may be recycled once the GPU finishes them.
    u64 epoch{1};

    // Hand the open command buffer's transient memory to `cb`, just committed.
    static bool gpu_stats_enabled() {
        static const bool on = std::getenv("PS4_FLIP_STATS") != nullptr;
        return on;
    }
    static std::atomic<int>& stat_frames() { static std::atomic<int> v{0}; return v; }
    static std::atomic<long long>& stat_busy_us() { static std::atomic<long long> v{0}; return v; }
    static void note_gpu_frame() {
        static std::atomic<double> since{0};
        const double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        stat_frames().fetch_add(1);
        if (now - since.load() >= 1.0) {
            std::fprintf(stderr, "[fps] gpu %d frames, %lld ms busy\n", stat_frames().exchange(0),
                         stat_busy_us().exchange(0) / 1000);
            since.store(now);
        }
    }

    // Call before committing `cb`: Metal rejects handlers on a committed buffer.
    static void watch_gpu_time(id<MTLCommandBuffer> cb) {
        if (!gpu_stats_enabled()) return;
        [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if (done.GPUEndTime > done.GPUStartTime)
                stat_busy_us().fetch_add(static_cast<long long>((done.GPUEndTime - done.GPUStartTime) * 1e6));
        }];
    }

    void push_in_flight(id<MTLCommandBuffer> cb) {
        in_flight.push_back(InFlight{cb, transient_bytes, std::move(active_chunks), std::move(active_guest)});
        in_flight_bytes += transient_bytes;
        transient_bytes = 0;
        active_chunks.clear();
        active_guest.clear();
        ++epoch;
    }

    void retire_in_flight(bool wait_for_budget) {
        while (!in_flight.empty()) {
            id<MTLCommandBuffer> cb = in_flight.front().cb;
            const bool done = cb.status == MTLCommandBufferStatusCompleted || cb.status == MTLCommandBufferStatusError;
            if (!done) {
                if (!wait_for_budget || in_flight_bytes <= kMaxInFlightBytes) break;
                [cb waitUntilCompleted];
            }
            in_flight_bytes -= in_flight.front().bytes;
            for (Chunk& c : in_flight.front().chunks) {
                c.used = 0;
                if (free_chunks.size() < kMaxFreeChunks && c.size == kChunkBytes) free_chunks.push_back(c);
            }
            for (GuestChunk& g : in_flight.front().guest_chunks) {
                g.used = 0;
                free_guest.push_back(g);
            }
            in_flight.pop_front();
        }
    }
    bool last_frame_completed{true};
    u32 width{0};
    u32 height{0};

    // Depth/stencil buffers by guest depth-surface address (0 = none bound
    // yet) and pass size. A new buffer is cleared to 0 by the first pass that
    // uses it. The size is part of the key because Metal wants the depth
    // attachment to match the colour attachments, and a game renders passes of
    // several sizes against one depth address (mip chains, half and quarter
    // resolution): keyed by address alone, the buffer was thrown away and
    // reallocated on every size change -- hundreds of 1080p depth textures a
    // frame in inFAMOUS Second Son, each kept alive by the frame's command
    // buffer, which took the process past 40 GB.
    struct DepthBuffer {
        id<MTLTexture> texture{nil};
        bool initialized{false};
    };
    using DepthKey = std::tuple<u64, u32, u32>;   // address, width, height
    std::map<DepthKey, DepthBuffer> depth_buffers;
    u64 depth_bytes{0};
    DepthKey encoder_depth_buffer{};
    // Host memory the surface caches may hold before unused entries go.
    static constexpr u64 kDepthBudgetBytes = 512ull << 20;
    static constexpr u64 kColorBudgetBytes = 768ull << 20;
    static u64 surface_bytes(u32 w, u32 h, MTLPixelFormat fmt) {
        u64 bpp = 4;
        switch (fmt) {
        case MTLPixelFormatDepth32Float_Stencil8:
        case MTLPixelFormatRGBA16Float: case MTLPixelFormatRGBA16Unorm: bpp = 8; break;
        case MTLPixelFormatRGBA32Float: bpp = 16; break;
        case MTLPixelFormatR8Unorm: bpp = 1; break;
        case MTLPixelFormatRG8Unorm: case MTLPixelFormatR16Float: case MTLPixelFormatR16Unorm: bpp = 2; break;
        default: break;
        }
        return u64(w) * h * bpp;
    }
    u64 color_bytes() const {
        u64 n = 0;
        for (const auto& [k, cb] : color_buffers)
            if (cb.texture) n += surface_bytes(cb.width, cb.height, cb.format);
        return n;
    }
    u64 depth_key{0};
    u64 encoder_depth_key{0};

    // Offscreen color render targets by guest surface address.
    struct ColorBuffer {
        id<MTLTexture> texture{nil};
        u32 width{0};
        u32 height{0};
        MTLPixelFormat format{MTLPixelFormatBGRA8Unorm};
        bool initialized{false};
    };
    std::map<u64, ColorBuffer> color_buffers;
    std::function<void(u64, void*)> evict_hook;
    std::array<u64, 8> color_keys{};
    std::array<u64, 8> encoder_color_keys{};
    std::set<u64> display_buffers;

    // (Re)create the texture for `key` when its size or format changes.
    // Only set_color_target() calls this; opening a pass just looks the
    // target up, so its contents survive across passes and frames.
    ColorBuffer& color_buffer(u64 key, u32 w, u32 h, MTLPixelFormat fmt) {
        ColorBuffer& cb = color_buffers[key];
        const u32 tw = w > 0 ? w : width;
        const u32 th = h > 0 ? h : height;
        if (!cb.texture || cb.width != tw || cb.height != th || cb.format != fmt) {
            MTLTextureDescriptor* d =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                   width:tw
                                                                  height:th
                                                               mipmapped:NO];
            // ShaderWrite: compute image_store writes surfaces in place.
            d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            d.storageMode = MTLStorageModeShared;
            cb.texture = [device newTextureWithDescriptor:d];
            cb.width = tw;
            cb.height = th;
            cb.format = fmt;
            cb.initialized = false;
        }
        return cb;
    }
    ColorBuffer* find_color(u64 key) {
        if (key == 0 || display_buffers.count(key)) return nullptr;
        auto it = color_buffers.find(key);
        return it != color_buffers.end() && it->second.texture ? &it->second : nullptr;
    }

    // Depth buffers match the colour attachments of the pass they are used
    // with (Metal requires equal attachment sizes).
    DepthBuffer& depth_buffer(u64 key, u32 w, u32 h) {
        const DepthKey dk{key, w, h};
        if (!depth_buffers.count(dk) && depth_bytes + surface_bytes(w, h, MTLPixelFormatDepth32Float_Stencil8) >
                                            kDepthBudgetBytes) {
            // Over budget: drop every buffer the open pass does not use.
            for (auto it = depth_buffers.begin(); it != depth_buffers.end();) {
                if (active_render_encoder && it->first == encoder_depth_buffer) { ++it; continue; }
                if (it->second.texture)
                    depth_bytes -= surface_bytes(std::get<1>(it->first), std::get<2>(it->first),
                                                 MTLPixelFormatDepth32Float_Stencil8);
                it = depth_buffers.erase(it);
            }
        }
        DepthBuffer& db = depth_buffers[dk];
        if (!db.texture) {
            MTLTextureDescriptor* d =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float_Stencil8
                                                                   width:w
                                                                  height:h
                                                               mipmapped:NO];
            d.usage = MTLTextureUsageRenderTarget;
            d.storageMode = MTLStorageModePrivate;
            db.texture = [device newTextureWithDescriptor:d];
            if (db.texture) depth_bytes += surface_bytes(w, h, MTLPixelFormatDepth32Float_Stencil8);
            db.initialized = false;
        }
        return db;
    }

    void abort_active_frame() noexcept {
        active_render_encoder = nil;
        active_compute_encoder = nil;
        active_command_buffer = nil;
    }
};

MetalBackend::MetalBackend() : m_impl(std::make_unique<Impl>()) {}

MetalBackend::~MetalBackend() = default;

MetalBackend::MetalBackend(MetalBackend&&) noexcept = default;
MetalBackend& MetalBackend::operator=(MetalBackend&&) noexcept = default;

bool MetalBackend::initialize() {
    @autoreleasepool {
        m_impl->device = MTLCreateSystemDefaultDevice();
        if (!m_impl->device) {
            return false;
        }

        m_impl->command_queue = [m_impl->device newCommandQueue];
        if (!m_impl->command_queue) {
            return false;
        }

        return true;
    }
}

bool MetalBackend::is_initialized() const noexcept {
    return m_impl && m_impl->device != nil && m_impl->command_queue != nil;
}

std::string MetalBackend::device_name() const {
    if (!is_initialized()) {
        return "None";
    }
    @autoreleasepool {
        NSString* name = [m_impl->device name];
        return name ? [name UTF8String] : "Unknown Apple Silicon GPU";
    }
}

bool MetalBackend::create_framebuffer(u32 width, u32 height) {
    if (!is_initialized() || width == 0 || height == 0) {
        return false;
    }

    @autoreleasepool {
        MTLTextureDescriptor* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                         width:width
                                                                                        height:height
                                                                                     mipmapped:NO];
        desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        desc.storageMode = MTLStorageModeShared; // Unified memory accessible by both CPU and GPU

        m_impl->framebuffer = [m_impl->device newTextureWithDescriptor:desc];
        if (!m_impl->framebuffer) {
            return false;
        }

        m_impl->width = width;
        m_impl->height = height;
        m_impl->depth_buffers.clear();
        m_impl->depth_bytes = 0;
        m_impl->color_buffers.clear();
        m_impl->color_keys.fill(0);
        m_impl->encoder_color_keys.fill(0);
        return true;
    }
}

u32 MetalBackend::width() const noexcept {
    return m_impl ? m_impl->width : 0;
}

u32 MetalBackend::height() const noexcept {
    return m_impl ? m_impl->height : 0;
}

bool MetalBackend::clear_screen(ColorRGBA color) {
    if (!begin_frame()) {
        return false;
    }

    if (!encode_clear(color)) {
        m_impl->abort_active_frame();
        return false;
    }

    return submit_frame(true);
}

bool MetalBackend::begin_frame() {
    if (!is_initialized()) {
        std::cerr << "[Metal] Cannot begin frame before initialization\n";
        return false;
    }
    if (!m_impl->framebuffer) {
        std::cerr << "[Metal] Cannot begin frame without a framebuffer\n";
        return false;
    }
    if (m_impl->active_command_buffer) {
        std::cerr << "[Metal] Cannot begin frame while another frame is active\n";
        return false;
    }

    @autoreleasepool {
        debug::capture_begin(m_impl->submitted_frames + 1, (__bridge void*)m_impl->device);
        m_impl->active_command_buffer = [m_impl->command_queue commandBuffer];
        if (!m_impl->active_command_buffer) {
            std::cerr << "[Metal] Failed to create frame command buffer\n";
            return false;
        }
        m_impl->active_render_encoder = nil;
        m_impl->active_compute_encoder = nil;
        return true;
    }
}

bool MetalBackend::encode_clear(ColorRGBA color) {
    if (!is_initialized()) {
        std::cerr << "[Metal] Cannot encode clear before initialization\n";
        return false;
    }
    if (!m_impl->framebuffer) {
        std::cerr << "[Metal] Cannot encode clear without a framebuffer\n";
        return false;
    }
    if (!m_impl->active_command_buffer || m_impl->active_render_encoder || m_impl->active_compute_encoder) {
        std::cerr << "[Metal] Cannot encode clear without an available active frame\n";
        return false;
    }

    @autoreleasepool {
        MTLRenderPassDescriptor* pass_desc = [MTLRenderPassDescriptor renderPassDescriptor];
        pass_desc.colorAttachments[0].texture = m_impl->framebuffer;
        pass_desc.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass_desc.colorAttachments[0].clearColor = MTLClearColorMake(color.r, color.g, color.b, color.a);
        pass_desc.colorAttachments[0].storeAction = MTLStoreActionStore;

        m_impl->active_render_encoder =
            [m_impl->active_command_buffer renderCommandEncoderWithDescriptor:pass_desc];
        if (!m_impl->active_render_encoder) {
            std::cerr << "[Metal] Failed to create clear render encoder\n";
            m_impl->abort_active_frame();
            return false;
        }

        debug::capture_render_pass((__bridge void*)pass_desc, m_impl->color_keys.data());
        end_render_encoder();
        return true;
    }
}

bool MetalBackend::submit_frame(bool wait_for_completion) {
    if (!is_initialized()) {
        std::cerr << "[Metal] Cannot submit frame before initialization\n";
        return false;
    }

    if (!m_impl->active_command_buffer) {
        std::cerr << "[Metal] Cannot submit frame when no frame is active\n";
        return false;
    }

    @autoreleasepool {
        end_render_encoder();
        end_compute_encoder();
        wait_for_completion = wait_for_completion || debug::capture_active();

        id<MTLCommandBuffer> command_buffer = m_impl->active_command_buffer;
        [command_buffer addCompletedHandler:^(id<MTLCommandBuffer> cb) {
            if (cb.GPUEndTime > cb.GPUStartTime) {
                g_last_frame_gpu_ms.store((cb.GPUEndTime - cb.GPUStartTime) * 1000.0, std::memory_order_relaxed);
            }
        }];
        // PS4_FLIP_STATS: frames presented and GPU time per second (all of a
        // frame's command buffers, including those committed early by splits).
        if (Impl::gpu_stats_enabled()) {
            static u64 frames = 0;
            if ((++frames % 30) == 0)
                std::fprintf(stderr, "[passes] frame %llu: %llu render passes, %llu MB of attachments\n",
                             (unsigned long long)frames, (unsigned long long)m_impl->passes_this_frame,
                             (unsigned long long)(m_impl->pass_bytes_this_frame >> 20));
            if ((frames % 30) == 0) {
                for (auto& [k, v] : m_impl->end_reasons) std::fprintf(stderr, "[passes]   ended by %s: %llu\n", k.c_str(), (unsigned long long)v);
            }
            m_impl->end_reasons.clear();
            m_impl->passes_this_frame = 0;
            m_impl->pass_bytes_this_frame = 0;
            [command_buffer addCompletedHandler:^(id<MTLCommandBuffer>) { Impl::note_gpu_frame(); }];
        }
        Impl::watch_gpu_time(command_buffer);
        [command_buffer commit];
        m_impl->push_in_flight(command_buffer);
        m_impl->retire_in_flight(true);
        if (wait_for_completion) {
            [command_buffer waitUntilCompleted];
        }

        m_impl->last_frame_completed =
            command_buffer.status == MTLCommandBufferStatusCompleted;
        if (command_buffer.status == MTLCommandBufferStatusError) {
            std::cerr << "[Metal] Frame command buffer failed\n";
        }
        m_impl->last_submitted_command_buffer =
            m_impl->last_frame_completed ? nil : command_buffer;
        if (debug::capture_active()) {
            debug::capture_texture(0, (__bridge void*)m_impl->framebuffer);
            for (const auto& [key, cb] : m_impl->color_buffers)
                if (cb.initialized) debug::capture_texture(key, (__bridge void*)cb.texture);
        }
        debug::capture_end();
        ++m_impl->submitted_frames;
        m_impl->active_command_buffer = nil;
        m_impl->active_render_encoder = nil;
        m_impl->active_compute_encoder = nil;

        debug::at_frame(m_impl->submitted_frames);
        return command_buffer.status != MTLCommandBufferStatusError &&
               (!wait_for_completion || m_impl->last_frame_completed);
    }
}

void MetalBackend::note_transient_bytes(u64 bytes) noexcept {
    if (m_impl) m_impl->transient_bytes += bytes;
}

void MetalBackend::set_guest_snapshot_region(u64 base, u64 size) {
    if (!m_impl || !m_impl->free_guest.empty() || !m_impl->active_guest.empty()) return;
    for (u64 at = base; at + Impl::kChunkBytes <= base + size; at += Impl::kChunkBytes)
        m_impl->free_guest.push_back(Impl::GuestChunk{at, 0});
}

u64 MetalBackend::command_buffer_epoch() const noexcept { return m_impl ? m_impl->epoch : 0; }

u64 MetalBackend::guest_snapshot_alloc(u64 size, u64 align) {
    if (!m_impl || size == 0 || size > Impl::kChunkBytes) return 0;
    Impl& im = *m_impl;
    if (align < 16) align = 16;
    if (!im.active_guest.empty()) {
        Impl::GuestChunk& g = im.active_guest.back();
        const u64 off = (g.used + align - 1) & ~(align - 1);
        if (off + size <= Impl::kChunkBytes) {
            g.used = off + size;
            im.transient_bytes += size;
            return g.base + off;
        }
    }
    // A fresh chunk: free now, or once the oldest committed work finishes.
    while (im.free_guest.empty() && !im.in_flight.empty()) {
        [im.in_flight.front().cb waitUntilCompleted];
        im.retire_in_flight(false);
    }
    if (im.free_guest.empty()) return 0;
    Impl::GuestChunk g = im.free_guest.back();
    im.free_guest.pop_back();
    g.used = size;
    im.active_guest.push_back(g);
    im.transient_bytes += size;
    return g.base;
}

MetalBackend::TransientSlice MetalBackend::transient_alloc(u64 size, u64 align) {
    TransientSlice out;
    if (!m_impl || !m_impl->device) return out;
    if (size == 0) size = 16;
    if (align < 16) align = 16;
    Impl& im = *m_impl;
    if (!im.active_chunks.empty()) {
        Impl::Chunk& c = im.active_chunks.back();
        const u64 off = (c.used + align - 1) & ~(align - 1);
        if (off + size <= c.size) {
            c.used = off + size;
            im.transient_bytes += size;
            out.buffer = (__bridge void*)c.buf;
            out.offset = off;
            out.ptr = static_cast<u8*>(c.buf.contents) + off;
            return out;
        }
    }
    Impl::Chunk c;
    if (size <= Impl::kChunkBytes && !im.free_chunks.empty()) {
        c = im.free_chunks.back();
        im.free_chunks.pop_back();
    } else {
        c.size = size <= Impl::kChunkBytes ? Impl::kChunkBytes : ((size + 16383) & ~u64{16383});
        c.buf = [im.device newBufferWithLength:c.size options:MTLResourceStorageModeShared];
        if (!c.buf) return out;
    }
    c.used = size;
    im.active_chunks.push_back(c);
    im.transient_bytes += size;
    out.buffer = (__bridge void*)c.buf;
    out.offset = 0;
    out.ptr = static_cast<u8*>(c.buf.contents);
    return out;
}

// Commit the open command buffer and continue the frame in a new one when it
// holds kSplitBytes of per-draw allocations. Called before a draw or dispatch
// opens an encoder, so no draw is split. Ending a render pass costs a full
// store and reload of its attachments on a tile GPU, so while a render pass
// would stay open the split waits until kHardSplitBytes: splitting at 64 MB
// mid-pass ended ~40 of inFAMOUS Second Son's ~155 passes per frame.
// `at_pass_boundary`: the caller is about to end the render pass anyway.
void MetalBackend::split_if_needed(bool at_pass_boundary) {
    if (!m_impl || !m_impl->active_command_buffer || debug::capture_active()) return;
    const bool mid_pass = m_impl->active_render_encoder && !at_pass_boundary;
    if (m_impl->transient_bytes < (mid_pass ? Impl::kHardSplitBytes : Impl::kSplitBytes)) return;
    @autoreleasepool {
        end_render_encoder();
        end_compute_encoder();
        id<MTLCommandBuffer> cb = m_impl->active_command_buffer;
        Impl::watch_gpu_time(cb);
        [cb commit];
        m_impl->push_in_flight(cb);
        m_impl->active_command_buffer = [m_impl->command_queue commandBuffer];
        m_impl->retire_in_flight(true);
    }
}

bool MetalBackend::draw_timing_enabled() noexcept {
    static const bool on = std::getenv("PS4_GPU_DRAW_TIMING") != nullptr;
    if (!on) return false;
    // PS4_GPU_DRAW_TIMING_AFTER_S / _FOR_S: only time draws in that window
    // (seconds since the first check), e.g. once the scene of interest is up.
    static const double after = [] {
        const char* v = std::getenv("PS4_GPU_DRAW_TIMING_AFTER_S");
        return v ? std::atof(v) : 0.0;
    }();
    static const double span = [] {
        const char* v = std::getenv("PS4_GPU_DRAW_TIMING_FOR_S");
        return v ? std::atof(v) : 1e12;
    }();
    static const auto t0 = std::chrono::steady_clock::now();
    const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return t >= after && t < after + span;
}

double MetalBackend::time_draw(const char* label) {
    if (!m_impl || !m_impl->active_command_buffer || debug::capture_active()) return 0;
    static const double threshold_ms = [] {
        const char* v = std::getenv("PS4_GPU_DRAW_TIMING_MS");
        return v ? std::atof(v) : 20.0;
    }();
    @autoreleasepool {
        end_render_encoder();
        end_compute_encoder();
        id<MTLCommandBuffer> cb = m_impl->active_command_buffer;
        Impl::watch_gpu_time(cb);
        [cb commit];
        [cb waitUntilCompleted];
        const double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        if (ms >= threshold_ms) std::fprintf(stderr, "[gpu-draw] %.1f ms  %s\n", ms, label);
        m_impl->push_in_flight(cb);
        m_impl->retire_in_flight(false);
        m_impl->active_command_buffer = [m_impl->command_queue commandBuffer];
        return ms;
    }
}

bool MetalBackend::ensure_render_encoder(bool clear, ColorRGBA color) {
    if (!is_initialized() || !m_impl->active_command_buffer || !m_impl->framebuffer) {
        return false;
    }
    split_if_needed(/*at_pass_boundary=*/false);
    if (m_impl->active_compute_encoder) {
        end_compute_encoder();
    }
    if (m_impl->active_render_encoder) {
        return true;
    }
    @autoreleasepool {
        MTLRenderPassDescriptor* pass_desc = [MTLRenderPassDescriptor renderPassDescriptor];

        // Colour attachments. Slot 0 is the screen framebuffer unless an
        // offscreen target is bound; only the screen takes the frame's clear.
        // Offscreen targets keep their contents (a new one starts zeroed).
        u32 pass_w = m_impl->width, pass_h = m_impl->height;
        for (u32 slot = 0; slot < 8; ++slot) {
            Impl::ColorBuffer* cb = m_impl->find_color(m_impl->color_keys[slot]);
            auto* att = pass_desc.colorAttachments[slot];
            if (cb) {
                att.texture = cb->texture;
                att.loadAction = cb->initialized ? MTLLoadActionLoad : MTLLoadActionClear;
                att.clearColor = MTLClearColorMake(0, 0, 0, 0);
                cb->initialized = true;
                if (slot == 0) { pass_w = cb->width; pass_h = cb->height; }
            } else if (slot == 0) {
                att.texture = m_impl->framebuffer;
                att.loadAction = clear ? MTLLoadActionClear : MTLLoadActionLoad;
                att.clearColor = MTLClearColorMake(color.r, color.g, color.b, color.a);
            } else {
                continue;
            }
            att.storeAction = MTLStoreActionStore;
        }

        Impl::DepthBuffer& db = m_impl->depth_buffer(m_impl->depth_key, pass_w, pass_h);
        if (db.texture) {
            // The host buffer stands in for the guest depth surface, so its
            // contents persist across passes and frames.
            const MTLLoadAction load = db.initialized ? MTLLoadActionLoad : MTLLoadActionClear;
            pass_desc.depthAttachment.texture = db.texture;
            pass_desc.depthAttachment.loadAction = load;
            pass_desc.depthAttachment.clearDepth = 0.0;
            pass_desc.depthAttachment.storeAction = MTLStoreActionStore;
            pass_desc.stencilAttachment.texture = db.texture;
            pass_desc.stencilAttachment.loadAction = load;
            pass_desc.stencilAttachment.clearStencil = 0;
            pass_desc.stencilAttachment.storeAction = MTLStoreActionStore;
            db.initialized = true;
        }
        debug::capture_render_pass((__bridge void*)pass_desc, m_impl->color_keys.data());
        m_impl->active_render_encoder =
            [m_impl->active_command_buffer renderCommandEncoderWithDescriptor:pass_desc];
        ++m_impl->passes_this_frame;
        if (Impl::gpu_stats_enabled()) {
            u64 bytes = 0;   // attachment bytes loaded or stored by this pass
            for (u32 slot = 0; slot < 8; ++slot) {
                id<MTLTexture> t = pass_desc.colorAttachments[slot].texture;
                if (t) bytes += Impl::surface_bytes(static_cast<u32>(t.width), static_cast<u32>(t.height), t.pixelFormat);
            }
            if (id<MTLTexture> d = pass_desc.depthAttachment.texture)
                bytes += Impl::surface_bytes(static_cast<u32>(d.width), static_cast<u32>(d.height), d.pixelFormat);
            m_impl->pass_bytes_this_frame += bytes;
        }
        m_impl->encoder_depth_key = m_impl->depth_key;
        m_impl->encoder_depth_buffer = Impl::DepthKey{m_impl->depth_key, pass_w, pass_h};
        m_impl->encoder_color_keys = m_impl->color_keys;
        return m_impl->active_render_encoder != nil;
    }
}

void* MetalBackend::active_render_encoder() const noexcept {
    return m_impl ? (__bridge void*)m_impl->active_render_encoder : nullptr;
}

bool MetalBackend::ensure_compute_encoder() {
    if (!is_initialized() || !m_impl->active_command_buffer) {
        return false;
    }
    split_if_needed(/*at_pass_boundary=*/true);   // a dispatch ends the render pass anyway
    if (m_impl->active_render_encoder) {
        end_render_encoder();
    }
    if (m_impl->active_compute_encoder) {
        return true;
    }
    @autoreleasepool {
        m_impl->active_compute_encoder = [m_impl->active_command_buffer computeCommandEncoder];
        return m_impl->active_compute_encoder != nil;
    }
}

void MetalBackend::end_compute_encoder() {
    if (m_impl && m_impl->active_compute_encoder) {
        [m_impl->active_compute_encoder endEncoding];
        m_impl->active_compute_encoder = nil;
        if (debug::capture_active()) {
            debug::capture_pass((__bridge void*)m_impl->active_command_buffer, "compute");
            m_impl->active_command_buffer = [m_impl->command_queue commandBuffer];
        }
    }
}

void* MetalBackend::active_compute_encoder() const noexcept {
    return m_impl ? (__bridge void*)m_impl->active_compute_encoder : nullptr;
}

u32 MetalBackend::depth_stencil_format() const noexcept {
    return static_cast<u32>(MTLPixelFormatDepth32Float_Stencil8);
}

void MetalBackend::set_depth_target(u64 key) {
    if (!m_impl || key == m_impl->depth_key) return;
    m_impl->depth_key = key;
    if (m_impl->active_render_encoder && m_impl->encoder_depth_key != key) end_render_encoder();
    // depth_buffer() bounds the host memory the depth buffers may hold.
}

void MetalBackend::register_display_buffer(u64 addr) {
    if (m_impl && addr != 0) {
        m_impl->display_buffers.insert(addr);
    }
}

bool MetalBackend::is_display_buffer(u64 addr) const noexcept {
    return m_impl && (addr == 0 || m_impl->display_buffers.count(addr) > 0);
}

void MetalBackend::set_color_target(u32 slot, u64 key, u32 width, u32 height, u32 pixel_format) {
    if (!m_impl || slot >= 8) return;
    const bool offscreen = key != 0 && !m_impl->display_buffers.count(key);
    const MTLPixelFormat fmt = pixel_format ? static_cast<MTLPixelFormat>(pixel_format) : MTLPixelFormatBGRA8Unorm;
    // A changed format, or a size the texture cannot hold, replaces it: the
    // open pass may still reference the old one. A smaller request keeps the
    // texture. The size comes from the screen scissor, which games change
    // per pass (Dragon Ball Xenoverse 2: 1080, 1078, 1073, 1064 rows), and
    // replacing the surface each time discarded the scene drawn into it.
    const Impl::ColorBuffer* cur = offscreen ? m_impl->find_color(key) : nullptr;
    const bool reshape = offscreen && (!cur || (width && width > cur->width) || (height && height > cur->height) ||
                                       cur->format != fmt);
    if (m_impl->color_keys[slot] == key && !reshape) return;
    if (m_impl->active_render_encoder) {
        bool bound = m_impl->encoder_color_keys[slot] != key;
        for (u32 s = 0; s < 8 && !bound; ++s) bound = reshape && m_impl->encoder_color_keys[s] == key;
        if (bound) end_render_encoder();
    }
    m_impl->color_keys[slot] = key;
    if (reshape) {
        // Growing in one dimension must not shrink the other.
        const bool same_fmt = cur && cur->format == fmt;
        m_impl->color_buffer(key, same_fmt ? std::max(width, cur->width) : width,
                             same_fmt ? std::max(height, cur->height) : height, fmt);
    }
    // Bound the host memory offscreen targets may hold. This was a count (32):
    // a frame with more targets than that had every unbound one evicted and
    // recreated, empty, each frame.
    if (m_impl->color_buffers.size() > 512 || (reshape && m_impl->color_bytes() > Impl::kColorBudgetBytes)) {
        for (auto it = m_impl->color_buffers.begin(); it != m_impl->color_buffers.end();) {
            bool in_use = false;
            for (u32 s = 0; s < 8; ++s) {
                if (it->first == m_impl->color_keys[s] || it->first == m_impl->encoder_color_keys[s]) {
                    in_use = true;
                    break;
                }
            }
            if (in_use) {
                ++it;
                continue;
            }
            if (m_impl->evict_hook && it->second.initialized && it->second.texture)
                m_impl->evict_hook(it->first, (__bridge void*)it->second.texture);
            it = m_impl->color_buffers.erase(it);
        }
    }
}

void MetalBackend::reset_color_targets() {
    if (!m_impl) return;
    bool had_nonzero = false;
    for (u32 s = 0; s < 8; ++s) {
        if (m_impl->color_keys[s] != 0) had_nonzero = true;
        m_impl->color_keys[s] = 0;
    }
    if (had_nonzero && m_impl->active_render_encoder) {
        end_render_encoder();
    }
}

bool MetalBackend::resolve_color(u64 src_key, u64 dst_key) {
    if (!is_initialized() || !m_impl->active_command_buffer) return false;
    auto surface = [this](u64 key) -> id<MTLTexture> {
        if (key == 0 || m_impl->display_buffers.count(key)) return m_impl->framebuffer;
        Impl::ColorBuffer* cb = m_impl->find_color(key);
        return cb && cb->initialized ? cb->texture : nil;
    };
    id<MTLTexture> src = surface(src_key);
    if (!src) return false;
    id<MTLTexture> dst = surface(dst_key);
    if (!dst && dst_key != 0) {   // an offscreen destination nothing has drawn to yet
        Impl::ColorBuffer& cb = m_impl->color_buffer(dst_key, static_cast<u32>(src.width),
                                                     static_cast<u32>(src.height), src.pixelFormat);
        cb.initialized = true;
        dst = cb.texture;
    }
    if (!dst || dst == src) return false;
    if (dst.pixelFormat != src.pixelFormat) {
        static bool s_logged = false;
        if (!s_logged) {
            s_logged = true;
            std::fprintf(stderr, "[Metal] resolve between formats %lu and %lu is not supported\n",
                         (unsigned long)src.pixelFormat, (unsigned long)dst.pixelFormat);
        }
        return false;
    }
    end_render_encoder();
    end_compute_encoder();
    @autoreleasepool {
        id<MTLBlitCommandEncoder> blit = [m_impl->active_command_buffer blitCommandEncoder];
        if (!blit) return false;
        const NSUInteger w = std::min(src.width, dst.width), h = std::min(src.height, dst.height);
        [blit copyFromTexture:src
                  sourceSlice:0
                  sourceLevel:0
                 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(w, h, 1)
                    toTexture:dst
             destinationSlice:0
             destinationLevel:0
            destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blit endEncoding];
    }
    return true;
}

void* MetalBackend::find_color_target(u64 key) const noexcept {
    if (!m_impl || key == 0) return nullptr;
    auto it = m_impl->color_buffers.find(key);
    if (it != m_impl->color_buffers.end() && it->second.texture) {
        return (__bridge void*)it->second.texture;
    }
    return nullptr;
}

void* MetalBackend::surface_texture(u64 key) const noexcept {
    if (!m_impl || key == 0) return nullptr;
    if (m_impl->display_buffers.count(key)) return (__bridge void*)m_impl->framebuffer;
    return find_color_target(key);
}

void* MetalBackend::storage_target(u64 key, u32 width, u32 height, u32 pixel_format) {
    if (!is_initialized() || key == 0) return nullptr;
    if (m_impl->display_buffers.count(key)) return (__bridge void*)m_impl->framebuffer;
    if (Impl::ColorBuffer* cb = m_impl->find_color(key)) {
        cb->initialized = true;
        return (__bridge void*)cb->texture;
    }
    const MTLPixelFormat fmt = pixel_format ? static_cast<MTLPixelFormat>(pixel_format) : MTLPixelFormatRGBA8Unorm;
    Impl::ColorBuffer& cb = m_impl->color_buffer(key, width, height, fmt);
    cb.initialized = true;
    return (__bridge void*)cb.texture;
}

void MetalBackend::set_surface_evict_hook(std::function<void(u64, void*)> hook) {
    if (m_impl) m_impl->evict_hook = std::move(hook);
}

void MetalBackend::flush_work() {
    if (!m_impl || !m_impl->active_command_buffer || debug::capture_active()) return;
    @autoreleasepool {
        end_render_encoder();
        end_compute_encoder();
        id<MTLCommandBuffer> cb = m_impl->active_command_buffer;
        Impl::watch_gpu_time(cb);
        [cb commit];
        m_impl->push_in_flight(cb);
        m_impl->active_command_buffer = [m_impl->command_queue commandBuffer];
        m_impl->retire_in_flight(false);
    }
}

void MetalBackend::flush_and_wait_idle() {
    if (!m_impl) return;
    flush_work();
    @autoreleasepool {
        for (auto& f : m_impl->in_flight) {
            id<MTLCommandBuffer> cb = f.cb;
            if (cb.status != MTLCommandBufferStatusCompleted && cb.status != MTLCommandBufferStatusError)
                [cb waitUntilCompleted];
        }
        m_impl->retire_in_flight(false);
    }
}

void MetalBackend::run_after_gpu(std::function<void()> fn) {
    if (!fn) return;
    id<MTLCommandBuffer> cb = m_impl ? m_impl->active_command_buffer : nil;
    if (!cb) {
        fn();
        return;
    }
    auto shared = std::make_shared<std::function<void()>>(std::move(fn));
    [cb addCompletedHandler:^(id<MTLCommandBuffer>) { (*shared)(); }];
}

void* MetalBackend::color_target_texture(u32 slot) const noexcept {
    if (!m_impl || slot >= 8) return nullptr;
    if (Impl::ColorBuffer* cb = m_impl->find_color(m_impl->color_keys[slot])) return (__bridge void*)cb->texture;
    return slot == 0 ? (__bridge void*)m_impl->framebuffer : nullptr;
}

bool MetalBackend::read_color_pixel(u64 key, u32 x, u32 y, u8& out_r, u8& out_g, u8& out_b, u8& out_a) const {
    if (!is_initialized()) return false;
    if (key == 0 || (m_impl && m_impl->display_buffers.count(key))) {
        return read_pixel(x, y, out_r, out_g, out_b, out_a);
    }
    auto it = m_impl->color_buffers.find(key);
    if (it == m_impl->color_buffers.end() || !it->second.texture) return false;
    id<MTLTexture> tex = it->second.texture;
    if (x >= it->second.width || y >= it->second.height) return false;
    @autoreleasepool {
        u8 raw[4] = {0, 0, 0, 0};
        MTLRegion region = MTLRegionMake2D(x, y, 1, 1);
        [tex getBytes:raw bytesPerRow:4 fromRegion:region mipmapLevel:0];
        if (tex.pixelFormat == MTLPixelFormatBGRA8Unorm) {
            out_b = raw[0];
            out_g = raw[1];
            out_r = raw[2];
            out_a = raw[3];
        } else {
            out_r = raw[0];
            out_g = raw[1];
            out_b = raw[2];
            out_a = raw[3];
        }
        return true;
    }
}

void MetalBackend::end_render_encoder() {
    // PS4_FLIP_STATS: count what ends render passes (each one stores and later
    // reloads its attachments on a tile GPU).
    if (m_impl && m_impl->active_render_encoder && Impl::gpu_stats_enabled()) {
        Dl_info info{};
        const char* who = dladdr(__builtin_return_address(0), &info) && info.dli_sname ? info.dli_sname : "?";
        ++m_impl->end_reasons[who];
    }
    if (m_impl && m_impl->active_render_encoder) {
        [m_impl->active_render_encoder endEncoding];
        m_impl->active_render_encoder = nil;
        if (debug::capture_active()) {
            debug::capture_pass((__bridge void*)m_impl->active_command_buffer, "render");
            m_impl->active_command_buffer = [m_impl->command_queue commandBuffer];
        }
    }
}

bool MetalBackend::wait_for_last_frame() {
    if (!is_initialized()) {
        std::cerr << "[Metal] Cannot wait for a frame before initialization\n";
        return false;
    }
    if (!m_impl->framebuffer) {
        std::cerr << "[Metal] Cannot wait for a frame without a framebuffer\n";
        return false;
    }
    if (!m_impl->last_submitted_command_buffer) {
        return true;
    }

    @autoreleasepool {
        id<MTLCommandBuffer> command_buffer = m_impl->last_submitted_command_buffer;
        if (command_buffer.status != MTLCommandBufferStatusCompleted &&
            command_buffer.status != MTLCommandBufferStatusError) {
            [command_buffer waitUntilCompleted];
        }
        m_impl->last_frame_completed =
            command_buffer.status == MTLCommandBufferStatusCompleted;
        if (command_buffer.status == MTLCommandBufferStatusError) {
            std::cerr << "[Metal] Last frame command buffer failed\n";
        }
        m_impl->last_submitted_command_buffer = nil;
        return m_impl->last_frame_completed;
    }
}

bool MetalBackend::frame_in_progress() const noexcept {
    return m_impl && m_impl->active_command_buffer != nil;
}

u64 MetalBackend::submitted_frame_count() const noexcept {
    return m_impl ? m_impl->submitted_frames : 0;
}

double MetalBackend::last_gpu_time_ms() const noexcept {
    return g_last_frame_gpu_ms.load(std::memory_order_relaxed);
}

bool MetalBackend::read_pixel(u32 x, u32 y, u8& out_r, u8& out_g, u8& out_b, u8& out_a) const {
    if (!is_initialized() || !m_impl->framebuffer) {
        return false;
    }

    if (x >= m_impl->width || y >= m_impl->height) {
        return false;
    }

    @autoreleasepool {
        u8 bgra[4] = {0, 0, 0, 0};
        MTLRegion region = MTLRegionMake2D(x, y, 1, 1);
        [m_impl->framebuffer getBytes:bgra bytesPerRow:4 fromRegion:region mipmapLevel:0];

        // Format is BGRA8Unorm
        out_b = bgra[0];
        out_g = bgra[1];
        out_r = bgra[2];
        out_a = bgra[3];
        return true;
    }
}

bool MetalBackend::upload_pixels(const void* pixel_data, usize bytes_per_row) {
    if (!is_initialized() || !m_impl->framebuffer || !pixel_data) {
        return false;
    }

    @autoreleasepool {
        MTLRegion region = MTLRegionMake2D(0, 0, m_impl->width, m_impl->height);
        [m_impl->framebuffer replaceRegion:region
                              mipmapLevel:0
                                withBytes:pixel_data
                              bytesPerRow:bytes_per_row];
        return true;
    }
}

void* MetalBackend::raw_device() const noexcept {
    return m_impl ? (__bridge void*)m_impl->device : nullptr;
}

void* MetalBackend::raw_command_queue() const noexcept {
    return m_impl ? (__bridge void*)m_impl->command_queue : nullptr;
}

void* MetalBackend::raw_framebuffer() const noexcept {
    return m_impl ? (__bridge void*)m_impl->framebuffer : nullptr;
}

} // namespace ps4
