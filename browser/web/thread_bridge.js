// Browser operations run on the coordinator; calling pthreads wait through
// Emscripten's proxy queue while promises leave this event loop available.
export function installThreadBridge(module, logger = console.error) {
  const bytes = (pointer, length) => module.vita3kHostBytes(pointer, length);
  const text = (pointer, length) => new TextDecoder().decode(new Uint8Array(bytes(pointer, length)));
  // Calls still in flight after 2 s are logged: a guest thread waits on each.
  const inFlight = new Map();
  let nextCall = 0, lastPool;
  setInterval(() => {
    const now = performance.now();
    for (const [id, { operation, started, args }] of inFlight)
      if (now - started > 2000) logger(`[thread-bridge] ${operation} pending ${((now - started) / 1000).toFixed(1)}s args=${args.slice(0, 4).join(",")} (call ${id})`);
    const pool = module.vita3kPoolStats?.();
    if (pool) {
      const summary = `[thread-bridge] pool idle=${pool.idle} busy=${pool.busy} misses=${pool.misses} calls in flight=${inFlight.size}`;
      if (summary !== lastPool) logger(summary);
      lastPool = summary;
    }
  }, 5000);
  // A scene may still be waiting for capacity when another thread presents.
  let gxmChain = Promise.resolve();
  const barrierSequence = new Map([['gxm-present', 2], ['gxm-read', 5], ['gxm-terminate', 0], ['gxm-capacity', 0], ['frame', 4]]);
  const staleBarrierResult = -2;
  let gxmFailure = null;
  let ring = null;
  // SceneRingHeader in thread_bridge.h. Only the producer advances head,
  // only this ordered coordinator advances tail so the producer can reclaim slots.
  const HEAD = 0, TAIL = 1, WAKEUP = 2, WAITING = 3, FAILED = 4, WAIT_US = 5, SUBMIT_US = 6, PENDING_BARRIERS = 7;
  function wakeProducer(header) {
    if (Atomics.load(header, WAITING) && Atomics.exchange(header, WAITING, 0))
      Atomics.notify(header, WAITING, 1);
  }
  function resetRing() {
    if (!ring) return;
    const { header } = ring;
    Atomics.store(header, TAIL, Atomics.load(header, HEAD));
    Atomics.store(header, FAILED, 0);
    Atomics.store(header, PENDING_BARRIERS, 0);
    Atomics.store(header, WAKEUP, 0);
  }
  function failRing() {
    Atomics.store(ring.header, FAILED, 1);
    wakeProducer(ring.header);
    module._vita3k_web_gxm_async_fail?.(ring.sessionGen);
  }
  function failGxm(error) {
    if (gxmFailure) return;
    gxmFailure = error || new Error('GXM operation failed');
    if (ring) failRing();
  }
  const inOrder = work => {
    const result = gxmChain.then(work);
    gxmChain = result.catch(() => {});
    return result;
  };
  const inOrderedGxm = (work, barrier = null) => inOrder(async () => {
    // A restart queued ahead of an old callback has already reset its count.
    if (barrier && barrier.generation !== ring?.sessionGen) return staleBarrierResult;
    try {
      if (gxmFailure) throw gxmFailure;
      if (barrier) await drainSceneRing(barrier.seq);
      return await work();
    } catch (error) {
      failGxm(error);
      throw gxmFailure;
    } finally {
      if (barrier) {
        const { header } = ring;
        if (Atomics.sub(header, PENDING_BARRIERS, 1) === 1 && !gxmFailure
            && ((Atomics.load(header, HEAD) - Atomics.load(header, TAIL)) | 0) > 0
            && Atomics.compareExchange(header, WAKEUP, 0, 1) === 0)
          module.vita3kGxmDrainRing();
      }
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
  function submitScene(gxm, a, words, buf) {
    const tex = bytes(a[4], a[5]);
    return gxm.supportsSharedUploads() ? gxm.trySubmitScene(words, buf, tex, true)
      : gxm.trySubmitScene(words, stage(0, buf), stage(1, tex), true);
  }
  function report(header, waitPtr, submitPtr, waitMs, submitMs) {
    if (header) {
      Atomics.add(header, WAIT_US, Math.round(waitMs * 1000));
      Atomics.add(header, SUBMIT_US, Math.round(submitMs * 1000));
    } else {
      writeUint32(waitPtr, waitMs * 1000);
      writeUint32(submitPtr, submitMs * 1000);
    }
  }
  function acceptScene(gxm, a, waitPtr, submitPtr, header) {
    const started = performance.now();
    const buf = bytes(a[2], a[3]);
    const words = new Uint32Array(buf.buffer, module.vita3kHostOffset(a[0], a[1] * 4), a[1]);
    const pending = gxm.prepareScenePipelines(words);
    if (!pending && gxm.hasCapacityForScene() && submitScene(gxm, a, words, buf)) {
      report(header, waitPtr, submitPtr, 0, performance.now() - started);
      return 0;
    }
    return resumeScene(gxm, a, words, buf, pending, started, waitPtr, submitPtr, header);
  }
  async function resumeScene(gxm, a, words, buf, pending, started, waitPtr, submitPtr, header) {
    let waitMs = 0;
    try {
      if (pending) {
        const waitStart = performance.now();
        try { await pending; }
        finally { waitMs += performance.now() - waitStart; }
        if (gxm.hasCapacityForScene() && submitScene(gxm, a, words, buf)) return 0;
      }
      do {
        const waitStart = performance.now();
        try { await gxm.waitForCapacity(); }
        finally { waitMs += performance.now() - waitStart; }
      } while (!gxm.hasCapacityForScene() || !submitScene(gxm, a, words, buf));
      return 0;
    } finally {
      report(header, waitPtr, submitPtr, waitMs, performance.now() - started - waitMs);
    }
  }
  async function drainSceneRing(targetSeq = null) {
    if (gxmFailure) throw gxmFailure;
    const { header, descriptors, slots, args } = ring;
    let tail = Atomics.load(header, TAIL) >>> 0;
    for (;;) {
      // Read head first. A barrier reserved after this check must include this prefix.
      const limit = targetSeq ?? Atomics.load(header, HEAD);
      if (targetSeq === null && Atomics.load(header, PENDING_BARRIERS)) {
        Atomics.store(header, WAKEUP, 0);
        return;
      }
      if (((limit - tail) | 0) > 0) {
        const offset = (tail & (slots - 1)) * 6;
        for (let i = 0; i < 6; ++i) args[i] = Number(descriptors[offset + i]);
        const pending = acceptScene(module.vita3kGxm, args, 0, 0, header);
        if (pending) await pending;
        tail = (tail + 1) >>> 0;
        Atomics.store(header, TAIL, tail);
        wakeProducer(header);
        continue;
      }
      if (targetSeq !== null) return;
      // A producer that saw the old wake bit left its work for this drain.
      Atomics.store(header, WAKEUP, 0);
      if ((Atomics.load(header, HEAD) >>> 0) === tail || Atomics.compareExchange(header, WAKEUP, 0, 1)) return;
    }
  }
  module.vita3kGxmDrainRing = () => {
    const session = ring;
    const result = inOrderedGxm(() => session && session === ring && drainSceneRing());
    result.catch(error => logger('[thread-bridge] scene drain failed: ' + (error.stack || error)));
    return result;
  };
  module.vita3kThreadCall = async (operation, a) => {
    const id = ++nextCall;
    inFlight.set(id, { operation, started: performance.now(), args: a });
    try {
      // A CPU frame submitted after gxm-terminate must follow its final GPU frame.
      if (operation !== 'frame' && !operation.startsWith('gxm-')) return await dispatch(operation, a);
      const work = () => dispatch(operation, a);
      // Slot 7 identifies calls that reserved a barrier before crossing the proxy queue.
      const index = barrierSequence.get(operation);
      if (index !== undefined && a[7])
        return await inOrderedGxm(work, { generation: a[7], seq: a[index] });
      // Registration errors skip individual shaders and remain recoverable.
      const ordered = operation === 'frame' || operation === 'gxm-init-v2' || operation === 'gxm-ring' || operation === 'gxm-program' ? inOrder : inOrderedGxm;
      return await ordered(work);
    } finally { inFlight.delete(id); }
  };
  const dispatch = async (operation, a) => {
    switch (operation) {
      case 'gxm-ring': {
        const [headerPtr, descriptorsPtr, slots, sessionGen] = a;
        if (slots !== 16) throw new Error('invalid GXM ring size');
        const h = bytes(headerPtr, 32), d = bytes(descriptorsPtr, slots * 48);
        ring = { sessionGen, header: new Int32Array(h.buffer, h.byteOffset, 8),
          descriptors: new BigUint64Array(d.buffer, d.byteOffset, slots * 6), slots, args: Array(6) };
        if (gxmFailure) {
          failRing();
          throw gxmFailure;
        }
        resetRing();
        return 0;
      }
      case 'gxm-init-v2': {
        resetRing();
        ring = null;
        gxmFailure = null;
        if (module.vita3kNullGpu) return 0;
        const scene = await import('./gxm_scene.js');
        await scene.init({
          submissionProtocol: a[0],
          titleId: module.vita3kTitleId,
          compilerURL: new URL('shaders/gxp_compiler.mjs', import.meta.url).href,
          nagaURL: new URL('shaders/naga.wasm', import.meta.url).href,
          wasiShimURL: new URL('shaders/wasi/index.js', import.meta.url).href,
          onDeviceLost(detail) {
            failGxm(new Error(detail.message));
            globalThis.vita3kWebOnGxmDevice?.(detail);
          },
          logger,
        });
        module.vita3kGxm = scene;
        await globalThis.vita3kGxmReady?.(scene);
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
