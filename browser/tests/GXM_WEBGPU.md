# GXM/WebGPU renderer

The runtime renders GXM on the GPU through one GXS2 scene stream per command
list. `browser/src/gxm_webgpu_bridge.cpp` walks the production
`renderer::Command` list and the recorded guest state and encodes passes,
draws, fixed-function state, textures and transfer writes into the stream;
`browser/web/gxm_scene.js`, running in the Worker, is its only consumer. It owns
the WebGPU device (acquired in `sceGxmInitialize`), translates GXP programs
in-browser through `browser/web/gxp_shader_adapter.js` (see
GXP_TRANSLATION.md), keeps render targets and textures on the GPU, and presents
a target to the OffscreenCanvas the page transferred, reading pixels back only
when asked (`?readback=N`, or every frame when no canvas is attached).

Display-sized targets use `VITA3K_RESOLUTION_SCALE` (worker `?scale=N`, range
1–4, default 1). Smaller intermediate targets stay at guest resolution (see
`resolution_scale()` in the bridge). The supported guest formats and states are
the translation tables in those two files. The shader patcher rejects invalid
vertex layouts at program creation. A draw the renderer cannot represent is
skipped and its reason logged once as `[gxm-skip]`; an unsupported command fails
its command list. Nothing is rendered implicitly.

## Scene stream

Submission protocol 2 uses three views. Command words start with `0x32535847`.
Vertex, index and uniform offsets address `bufData`. Mip levels, transfer
texels and masks address `texData`. Only the former goes to `writeBuffer`.
The coordinator consumes the views before releasing the producer, copying
the two payloads into separate reusable arrays only when shared uploads fail
the device probe.

The Worker appends scenes at aligned offsets in one upload buffer. It binds
the index buffer on format changes and adds the scene base to each draw's
first index, vertex offsets and dynamic bindings. A repeated uniform block
keeps its scene-local offset. Shader declarations select the texture and
sampler pairs in the pipeline layout. Cached groups identify the actual views
by generation, so replacing a view only invalidates groups that used it.

## Frame path

- `sceGxmInitialize` (`browser::gxm_initialize`) acquires the device through
  `gxm_scene.js` `init()` (`web_gxm_init`) and creates the `SceGxmDisplayQueue`
  guest thread.
- The Worker accepts command lists in order and normally submits all passes,
  the canvas blit and optional readback together at presentation. Surface
  reads, resource conflicts, upload buffer rollover and the idle timer also
  flush the batch. A queue texture write must follow submission of any prior
  draw that uses its destination.
- A full queue suspends the producer before it writes any part of the next
  scene. The same stream is retried when capacity returns. Guest notifications
  and sync signals follow acceptance into the batch and any requested surface
  sync. `sceGxmFinish` does not add a GPU completion fence. See
  `../PLAYER.md` for telemetry and the required Wasm rebuild.
- Surface sync is opt-in (`VITA3K_SURFACE_SYNC=1`; Worker `?surfaceSync=1`,
  `limbo_serve.mjs` `?surfaceSync=1`, probe `LIMBO_SURFACE_SYNC=1`): a scene
  that drew into a color surface is read back into guest memory, in the
  surface's layout (linear, tiled or swizzled), before its completions are
  published, for code that reads rendered pixels with the CPU.
- GPU rendering is layout-independent; what touches guest memory goes through
  the surface's layout: surface sync, textures over a rendered surface (the
  surface itself, or a pre-pass copy of the rectangle a texture covers, when
  layout, pitch and texel format match; otherwise guest memory, like desktop),
  and transfers (fill, copy, downscale), which run on the CPU, read a rendered
  source back first and write the texels they changed into the GPU copy.
- With MSAA, `SCE_GXM_COLOR_SURFACE_SCALE_MSAA_DOWNSCALE` renders at 1×,
  matching desktop Vita3K Vulkan. Without MSAA, the same flag renders at
  2×2 and resolves lazily with a box filter when the surface is read.
  These factors apply before the internal resolution scale. MSAA without
  downscale renders one pixel per sample.
- Switching MSAA or downscale modes recreates backed depth/stencil surfaces
  when the attachment dimensions change. As in desktop Vulkan's surface cache
  when an attachment outgrows its allocation, prior contents are discarded.
  WGSL cannot export stencil values to rescale them with the color surface.
- In the single-Worker build, `sceGxmDisplayQueueAddEntry` drains the queue
  inline. The threaded build runs the display queue on a host thread. In both
  builds the guest callback calls `sceDisplaySetFrameBuf`, which leads to
  `vita3k_web_present_frame`. The presentation code in
  `vita_display_bridge.cpp` presents the GPU target at the frame buffer
  address, or the guest rows for a CPU-drawn frame.

`browser/tests/gxm_surface_chromium.mjs` runs the VitaSDK fixture
`vita_gxm_surface_fixture` (tiled, swizzled, downscaled and multisampled
surfaces, textures over them, transfers) with and without surface sync.
It also checks indexed draws with 10/14/18/22-byte vertex strides, including
normalized integers, unaligned F32 data and an aligned stream alongside a
fully converted one.

Not covered by a test: viewport sub-rects and negative viewport x scale.
