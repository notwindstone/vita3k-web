// Browser operations run on the coordinator; calling pthreads wait through
// Emscripten's proxy queue while promises leave this event loop available.
export function installThreadBridge(module, logger = console.error) {
  const bytes = (pointer, length) => module.vita3kHostBytes(pointer, length);
  const text = (pointer, length) => new TextDecoder().decode(new Uint8Array(bytes(pointer, length)));
  // Calls still in flight after 2 s are logged: a guest thread waits on each.
  const inFlight = new Map();
  let nextCall = 0;
  setInterval(() => {
    const now = performance.now();
    for (const [id, { operation, started, args }] of inFlight)
      if (now - started > 2000) logger(`[thread-bridge] ${operation} pending ${((now - started) / 1000).toFixed(1)}s args=${args.slice(0, 4).join(",")} (call ${id})`);
    const pool = module.vita3kPoolStats?.();
    if (pool) logger(`[thread-bridge] pool idle=${pool.idle} busy=${pool.busy} misses=${pool.misses} calls in flight=${inFlight.size}`);
  }, 5000);
  // A scene may still be waiting for capacity when another thread presents.
  let gxmChain = Promise.resolve();
  let gxmFailure = null;
  const inOrder = (work) => {
    const result = gxmChain.then(work);
    gxmChain = result.catch(() => {});
    return result;
  };
  const inOrderedGxm = work => inOrder(async () => {
    if (gxmFailure) throw gxmFailure;
    try {
      return await work();
    } catch (error) {
      gxmFailure ??= error || new Error('GXM operation failed');
      throw gxmFailure;
    }
  });
  const writeUint32 = (ptr, value) => {
    if (!ptr) return;
    const view = bytes(ptr, 4);
    new DataView(view.buffer, view.byteOffset, 4).setUint32(0, Math.min(0xffffffff, Math.max(0, Math.round(value))), true);
  };
  // Only the coordinator writes staging. Ordered calls consume all CPU
  // views synchronously, including queue.writeBuffer and writeTexture.
  const staging = [new Uint8Array(0), new Uint8Array(0)];
  function stage(index, data) {
    if (data.length > staging[index].length)
      staging[index] = new Uint8Array(2 ** Math.ceil(Math.log2(data.length)));
    staging[index].set(data);
    return staging[index].subarray(0, data.length);
  }
  const submitScene = (gxm, a) => {
    const buf = bytes(a[2], a[3]), tex = bytes(a[4], a[5]);
    const words = new Uint32Array(buf.buffer, module.vita3kHostOffset(a[0], a[1] * 4), a[1]);
    return gxm.supportsSharedUploads() ? gxm.trySubmitScene(words, buf, tex)
      : gxm.trySubmitScene(words, stage(0, buf), stage(1, tex));
  };
  const acceptScene = async (gxm, a, waitPtr, submitPtr) => {
    let waitMs = 0, submitMs = 0;
    try {
      while (true) {
        if (gxm.hasCapacityForScene()) {
          const started = performance.now();
          try {
            if (submitScene(gxm, a)) return 0;
          } finally {
            submitMs += performance.now() - started;
          }
        }
        const started = performance.now();
        try { await gxm.waitForCapacity(); }
        finally { waitMs += performance.now() - started; }
      }
    } finally {
      writeUint32(waitPtr, waitMs * 1000);
      writeUint32(submitPtr, submitMs * 1000);
    }
  };
  module.vita3kThreadCall = async (operation, a) => {
    const id = ++nextCall;
    inFlight.set(id, { operation, started: performance.now(), args: a });
    try {
      // A CPU frame submitted after gxm-terminate must follow its final GPU frame.
      if (operation === 'frame') return await inOrder(() => dispatch(operation, a));
      if (!operation.startsWith('gxm-')) return await dispatch(operation, a);
      // Registration errors skip individual shaders and remain recoverable.
      const ordered = operation === 'gxm-init-v2' || operation === 'gxm-program' ? inOrder : inOrderedGxm;
      return await ordered(() => dispatch(operation, a));
    } finally { inFlight.delete(id); }
  };
  const dispatch = async (operation, a) => {
    switch (operation) {
      case 'gxm-init-v2': {
        gxmFailure = null;
        if (module.vita3kNullGpu) return 0;
        const scene = await import('./gxm_scene.js');
        await scene.init({
          submissionProtocol: a[0],
          compilerURL: new URL('shaders/gxp_compiler.mjs', import.meta.url).href,
          nagaURL: new URL('shaders/naga.wasm', import.meta.url).href,
          wasiShimURL: new URL('shaders/wasi/index.js', import.meta.url).href,
          logger,
        });
        module.vita3kGxm = scene;
        globalThis.vita3kGxmReady?.(scene);
        return 0;
      }
      case 'gxm-terminate':
        await module.vita3kGxm?.terminate();
        return 0;
      case 'gxm-program':
        await module.vita3kGxm?.registerProgram(a[0], bytes(a[1], a[2]), a[3] !== 0);
        return 0;
      case 'gxm-submit-v2': {
        const gxm = module.vita3kGxm;
        if (!gxm) return 0;
        return acceptScene(gxm, a, a[6], a[7]);
      }
      case 'gxm-capacity':
        await module.vita3kGxm?.waitForCapacity();
        return 0;
      case 'gxm-read': {
        if (!module.vita3kGxm) return 0;
        const [address, dest, width, height, pixelBytes] = a;
        await module.vita3kGxm.readTarget(address, width, height, pixelBytes, (mapped, stride) => {
          const row = width * pixelBytes;
          const output = bytes(dest, height * row);
          for (let y = 0; y < height; ++y)
            output.set(mapped.subarray(y * stride, y * stride + row), y * row);
        });
        return 0;
      }
      case 'gxm-present': {
        const gxm = module.vita3kGxm;
        if (!gxm) return 0;
        const configured = module.VITA3K_FRAME_READBACK;
        const every = configured !== undefined ? Number(configured) : (globalThis.vita3kHasCanvas ? 0 : 1);
        const onFrame = (...frame) => globalThis.vita3kWebOnGpuFrame?.(...frame);
        let waitMs = 0;
        try {
          while (true) {
            const result = gxm.presentTarget(a[0], onFrame, every);
            if (result !== null) return result ? 1 : 0;
            const started = performance.now();
            try { await gxm.waitForCapacity(); }
            finally { waitMs += performance.now() - started; }
          }
        } finally {
          writeUint32(a[1], waitMs * 1000);
        }
      }
      case 'audio':
        globalThis.vita3kWebOnAudio?.(a[0], a[1], a[2], bytes(a[3], a[4]), a[5]);
        return 0;
      case 'audio-ring': {
        // The page plays the ring straight from shared memory (audio_ring_worklet.js).
        const header = bytes(a[0], 32);
        globalThis.vita3kWebOnAudioRing?.({ buffer: header.buffer, offset: header.byteOffset, capacity: a[1],
          channels: a[2], freq: a[3], generation: a[4], port: a[5] });
        return 0;
      }
      case 'frame':
        globalThis.vita3kWebOnFrame?.(a[0], a[1], a[2], bytes(a[3], a[1] * a[2] * 4));
        return 0;
      case 'dialog':
        globalThis.vita3kWebOnDialog?.(JSON.parse(text(a[0], a[1])));
        return 0;
      case 'ime':
        globalThis.vita3kWebOnIme?.(JSON.parse(text(a[0], a[1])));
        return 0;
      case 'ime-take': {
        const input = globalThis.vita3kWebImeInputs?.shift();
        if (!input) return 0;
        const value = String(input.text ?? '');
        const length = Math.min(value.length, a[2]);
        const header = bytes(a[0], 16);
        const fields = new DataView(header.buffer, header.byteOffset, 16);
        fields.setUint32(0, input.id >>> 0, true);
        fields.setUint32(4, input.kind >>> 0, true);
        fields.setUint32(8, (input.caret ?? length) >>> 0, true);
        fields.setUint32(12, length, true);
        const output = bytes(a[1], length * 2);
        const units = new DataView(output.buffer, output.byteOffset, output.byteLength);
        for (let i = 0; i < length; ++i) units.setUint16(i * 2, value.charCodeAt(i), true);
        return 1;
      }
      case 'exit':
        globalThis.vita3kWebOnExit?.(a[0] | 0);
        return 0;
      default:
        throw new Error(`unknown coordinator operation: ${operation}`);
    }
  };
}
