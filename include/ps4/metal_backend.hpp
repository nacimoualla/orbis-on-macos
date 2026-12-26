#pragma once

#include "ps4/common.hpp"
#include <functional>
#include <memory>
#include <string>

namespace ps4 {

struct ColorRGBA {
    f32 r{0.0f};
    f32 g{0.0f};
    f32 b{0.0f};
    f32 a{1.0f};
};

class MetalBackend {
public:
    MetalBackend();
    ~MetalBackend();

    // Move semantics enabled
    MetalBackend(MetalBackend&&) noexcept;
    MetalBackend& operator=(MetalBackend&&) noexcept;

    // Non-copyable (owns Metal resources)
    MetalBackend(const MetalBackend&) = delete;
    MetalBackend& operator=(const MetalBackend&) = delete;

    /// Initialize Apple Silicon Metal device and command queue
    bool initialize();

    /// Check if Metal device is initialized
    [[nodiscard]] bool is_initialized() const noexcept;

    /// GPU name (e.g. "Apple M1", "Apple M2 Max", etc.)
    [[nodiscard]] std::string device_name() const;

    /// Create 2D offscreen BGRA8Unorm framebuffer
    bool create_framebuffer(u32 width = 1920, u32 height = 1080);

    /// Framebuffer dimensions
    [[nodiscard]] u32 width() const noexcept;
    [[nodiscard]] u32 height() const noexcept;

    /// Submit clear-screen render pass and wait for completion
    bool clear_screen(ColorRGBA color);

    /// Begin recording a frame for deferred submission
    bool begin_frame();

    /// Encode a clear operation into the active frame
    bool encode_clear(ColorRGBA color);

    /// Submit the active frame, optionally waiting for completion
    bool submit_frame(bool wait_for_completion);
    /// Ensure the active frame has a render encoder, clearing only on its first pass.
    bool ensure_render_encoder(bool clear, ColorRGBA color);
    /// Return the active render encoder as an opaque Objective-C pointer.
    [[nodiscard]] void* active_render_encoder() const noexcept;
    /// Ensure active frame has a compute command encoder. If a render encoder was open, ends it first.
    bool ensure_compute_encoder();
    /// End active compute command encoder without submitting frame.
    void end_compute_encoder();
    /// Return active compute command encoder as opaque Objective-C pointer.
    [[nodiscard]] void* active_compute_encoder() const noexcept;
    /// Depth/stencil attachment format (MTLPixelFormat) of every pass that
    /// ensure_render_encoder() opens; pipelines drawing there must match it.
    [[nodiscard]] u32 depth_stencil_format() const noexcept;
    /// Select the depth buffer for later passes, keyed by the guest address
    /// of the game's depth surface (host-only textures, framebuffer sized).
    /// Switching ends the open pass; the next one loads the new buffer.
    void set_depth_target(u64 key);

    /// Register guest address of display framebuffer (e.g. from VideoOut)
    void register_display_buffer(u64 addr);
    [[nodiscard]] bool is_display_buffer(u64 addr) const noexcept;

    /// Bind colour attachment `slot` (0-7) for later passes. `key` is the
    /// guest surface address: 0 or a registered display buffer means the
    /// screen framebuffer (slot 0; nothing for the other slots), anything else
    /// a host texture of `width` x `height` (0: framebuffer size) and
    /// `pixel_format` (MTLPixelFormat, 0: BGRA8Unorm). The texture keeps its
    /// contents until its size or format changes. A change of binding ends
    /// the open pass.
    void set_color_target(u32 slot, u64 key, u32 width = 0, u32 height = 0, u32 pixel_format = 0);
    /// Unbind every slot (slot 0 back to the screen).
    void reset_color_targets();
    /// CB resolve: copy the colour surface `src_key` into `dst_key` (keys as
    /// for set_color_target; a display buffer is the screen). Ends the open
    /// pass. False when either side has no host texture or their formats
    /// differ.
    bool resolve_color(u64 src_key, u64 dst_key);

    /// Find color target texture by guest key
    [[nodiscard]] void* find_color_target(u64 key) const noexcept;
    /// Host texture holding the surface at guest `key`: the screen for a
    /// display buffer, else the offscreen colour target (nullptr if none).
    [[nodiscard]] void* surface_texture(u64 key) const noexcept;
    /// Writable host texture for a compute image_store at guest `key`: the
    /// screen for a display buffer, else the offscreen surface, created at
    /// `width` x `height` / `pixel_format` (MTLPixelFormat, 0: RGBA8Unorm)
    /// when nothing has drawn there yet. Marked initialised so a later render
    /// pass loads what compute wrote instead of clearing it.
    [[nodiscard]] void* storage_target(u64 key, u32 width, u32 height, u32 pixel_format);
    /// Called with (guest key, id<MTLTexture>) just before a written offscreen
    /// surface is dropped from the cache, so its contents can go back to guest
    /// memory. Pass an empty function to remove it.
    void set_surface_evict_hook(std::function<void(u64, void*)> hook);
    /// Run `fn` once the GPU has finished the work encoded so far (on a Metal
    /// completion thread), or now when no frame is open.
    void run_after_gpu(std::function<void()> fn);
    /// Commit the work recorded so far (the frame continues in a new command
    /// buffer), so the GPU starts it and its completion handlers will run.
    void flush_work();
    /// flush_work(), then wait until the GPU has finished everything committed.
    void flush_and_wait_idle();

    /// Per-draw GPU allocations (vertex/constant snapshots, index and uniform
    /// buffers) live until the command buffer that uses them completes. Draw
    /// code reports their size here; once a frame has accumulated enough, the
    /// next draw commits the work so far and continues in a new command buffer.
    void note_transient_bytes(u64 bytes) noexcept;

    /// A slice of shared GPU memory valid until the command buffer recording
    /// the current draw completes; write it through `ptr` and bind `buffer`
    /// at `offset`. Counts toward the split threshold like
    /// note_transient_bytes. `buffer` is an id<MTLBuffer>; null on failure.
    struct TransientSlice {
        void* buffer{nullptr};
        u64 offset{0};
        u8* ptr{nullptr};
    };
    TransientSlice transient_alloc(u64 size, u64 align = 256);

    /// Reserve [base, base+size) of guest address space for draw snapshots
    /// (guest_snapshot_alloc). Must be memory the guest never uses.
    void set_guest_snapshot_region(u64 base, u64 size);
    /// A guest address in the snapshot region valid until the command buffer
    /// recording the current draw completes; 0 when none is available.
    u64 guest_snapshot_alloc(u64 size, u64 align = 16);
    /// Changes whenever the open command buffer is committed.
    [[nodiscard]] u64 command_buffer_epoch() const noexcept;

    /// PS4_GPU_DRAW_TIMING=1: submit the draw just encoded on its own, wait
    /// for it, and log it with `label` if the GPU took longer than
    /// PS4_GPU_DRAW_TIMING_MS (default 20). Slow; for finding expensive draws.
    /// Returns the draw's GPU time in milliseconds (0 when not timed).
    double time_draw(const char* label);
    [[nodiscard]] static bool draw_timing_enabled() noexcept;
    [[nodiscard]] void* color_target_texture(u32 slot) const noexcept;

    /// Read back pixel from a specific color target (or main framebuffer if key == 0)
    bool read_color_pixel(u64 key, u32 x, u32 y, u8& out_r, u8& out_g, u8& out_b, u8& out_a) const;

    /// End the active render encoder without submitting the frame.
    void end_render_encoder();

    /// Wait for the most recently submitted frame when it is incomplete
    bool wait_for_last_frame();

    /// Whether a frame is currently being recorded
    [[nodiscard]] bool frame_in_progress() const noexcept;

    /// Number of frames submitted since initialization
    [[nodiscard]] u64 submitted_frame_count() const noexcept;

    /// Most recent frame GPU execution time in milliseconds
    [[nodiscard]] double last_gpu_time_ms() const noexcept;

    /// Read back pixel value at (x, y) into 8-bit RGBA channels
    bool read_pixel(u32 x, u32 y, u8& out_r, u8& out_g, u8& out_b, u8& out_a) const;

    /// Upload CPU/guest pixel buffer (BGRA or RGBA) directly into Metal framebuffer texture
    bool upload_pixels(const void* pixel_data, usize bytes_per_row);

    /// Raw Metal pointers for window presentation and GPU subsystems
    [[nodiscard]] void* raw_device() const noexcept;
    [[nodiscard]] void* raw_command_queue() const noexcept;
    [[nodiscard]] void* raw_framebuffer() const noexcept;

private:
    void split_if_needed(bool at_pass_boundary);
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace ps4
