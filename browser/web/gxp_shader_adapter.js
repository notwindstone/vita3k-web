// Browser-only production GXP -> USSE/SPIR-V Wasm -> Naga WASI/WGSL adapter.
// No fetches to a compilation server, native executable, or shader lookup table.
// One instance is synchronous/non-reentrant during compilation; use a Worker for
// untrusted inputs/time limits. The native GXP decoder is not a hardened parser.
const COMPILER_VERSION = 'v2';
const translation = 'Vita3K USSE Wasm -> SPIR-V -> Naga WASI WGSL';

function validBlendState(s, requireSnapshot) {
  if (!Number.isInteger(s) || (s >>> 0) !== s) return false;
  if (s === 0 || s === 1) return true;
  const cop = (s >>> 6) & 7, aop = (s >>> 9) & 7;
  return !requireSnapshot && (s & 3) === 2 && (s >>> 28) === 1 && ((s >>> 2) & 15) !== 0
    && cop >= 1 && cop <= 5 && aop >= 1 && aop <= 5
    && ((s >>> 12) & 15) <= 11 && ((s >>> 16) & 15) <= 11
    && ((s >>> 20) & 15) <= 11 && ((s >>> 24) & 15) <= 11;
}

function openShaderCache() {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined' || !globalThis.crypto?.subtle) return resolve(null);
    const request = indexedDB.open('vita3k-gxp', 2);
    request.onupgradeneeded = event => {
      if (!event.oldVersion) request.result.createObjectStore('shaders');
      const recipes = request.result.createObjectStore('pipelines', { keyPath: ['versionKey', 'titleId', 'recipeKey'] });
      recipes.createIndex('byTitle', ['versionKey', 'titleId']);
    };
    request.onerror = () => reject(request.error);
    let blocked = false;
    request.onblocked = () => { blocked = true; resolve(null); };
    request.onsuccess = () => {
      const db = request.result;
      if (blocked) return db.close();
      db.onversionchange = () => db.close();
      resolve(db);
    };
  });
}

function readRequest(request) {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

async function loadCompiler(createCompiler, compilerBinary) {
  if (!compilerBinary) return createCompiler();
  const compilerModule = await WebAssembly.compile(compilerBinary);
  // Emscripten only supplies a success callback to instantiateWasm.
  let rejectInstantiation;
  const failure = new Promise((_, reject) => { rejectInstantiation = reject; });
  const compiler = createCompiler({
    instantiateWasm(imports, receiveInstance) {
      WebAssembly.instantiate(compilerModule, imports).then(receiveInstance).catch(rejectInstantiation);
    },
  });
  return Promise.race([compiler, failure]);
}

export async function createGXPShaderAdapter({ compilerURL, nagaURL, wasiShimURL }) {
  let cache;
  const disableCache = error => {
    console.warn('[gxm-scene] shader cache disabled:', error);
    cache?.close();
    cache = null;
  };
  const parsed = new URL(compilerURL, import.meta.url);
  let compilerWasmURL = null;
  if (parsed.pathname.endsWith('.mjs')) {
    parsed.pathname = parsed.pathname.slice(0, -4) + '.wasm';
    compilerWasmURL = parsed.href;
  }
  let [{ default: createCompiler }, shim, nagaBytes, compilerWasmBytes] = await Promise.all([
    import(compilerURL), import(wasiShimURL), fetch(nagaURL).then(r => {
      if (!r.ok) throw new Error(`Naga fetch failed: ${r.status}`);
      return r.arrayBuffer();
    }),
    compilerWasmURL ? fetch(compilerWasmURL).then(r => (r.ok ? r.arrayBuffer() : null)).catch(() => null) : Promise.resolve(null),
  ]);
  if (!WebAssembly.validate(nagaBytes)) throw new WebAssembly.CompileError('Invalid Naga Wasm module');
  const opening = openShaderCache().catch(disableCache);
  const compilerBinary = compilerWasmBytes?.byteLength ? new Uint8Array(compilerWasmBytes) : null;
  let nagaModule;
  const compiler = await loadCompiler(createCompiler, compilerBinary).catch(error => {
    opening.then(db => db?.close());
    throw error;
  });
  for (const name of ['_gxp_output_blend_state', '_gxp_compile_snapshot']) {
    if (typeof compiler[name] !== 'function') {
      opening.then(db => db?.close());
      throw new Error(`Incompatible GXP compiler: missing ${name}`);
    }
  }
  const { WASI, File, OpenFile, PreopenDirectory } = shim;
  const decoder = new TextDecoder();
  cache = await opening;
  if (!compilerBinary) {
    cache?.close();
    cache = null;
  }
  let versionKey = COMPILER_VERSION;
  if (cache) {
    try {
      const nagaPart = new Uint8Array(nagaBytes);
      const combined = new Uint8Array(nagaPart.byteLength + compilerBinary.byteLength);
      combined.set(nagaPart, 0);
      combined.set(compilerBinary, nagaPart.byteLength);
      const versionDigest = new Uint8Array(await crypto.subtle.digest('SHA-256', combined));
      versionKey = `${COMPILER_VERSION}:${Array.from(versionDigest.subarray(0, 8), b => b.toString(16).padStart(2, '0')).join('')}`;
    } catch (error) { disableCache(error); }
  }
  async function shaderHash(gxp) {
    if (!cache) return null;
    try {
      const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', gxp));
      return Array.from(digest, b => b.toString(16).padStart(2, '0')).join('');
    } catch (error) { disableCache(error); return null; }
  }

  function shaderKey(hash, formats, snapshot) {
    const digest = Uint8Array.from(hash.match(/../g), b => parseInt(b, 16));
    return [versionKey, digest.buffer, formats?.join(',') ?? '', +snapshot];
  }

  async function readCachedShader(hash, formats, snapshot = false) {
    if (!cache || typeof hash !== 'string' || !/^[0-9a-f]{64}$/i.test(hash)) return null;
    try {
      const store = cache.transaction('shaders').objectStore('shaders');
      const hit = await readRequest(store.get(shaderKey(hash, formats, snapshot)));
      if (hit?.spirv instanceof Uint8Array && hit.spirv.length && typeof hit.wgsl === 'string'
          && hit.wgsl.trim() && validBlendState(hit.blendState, snapshot))
        return { spirv: hit.spirv, wgsl: hit.wgsl, blendState: hit.blendState, translation };
    } catch (error) { disableCache(error); }
  }

  return {
    shaderHash, readCachedShader,
    async loadPipelineRecipes(titleId) {
      if (!cache) return [];
      try {
        const store = cache.transaction('pipelines').objectStore('pipelines');
        return await readRequest(store.index('byTitle').getAll([versionKey, titleId]));
      } catch (error) { disableCache(error); return []; }
    },
    async savePipelineRecipes(titleId, recipes) {
      if (!cache || !recipes.size) return;
      try {
        await new Promise((resolve, reject) => {
          const tx = cache.transaction('pipelines', 'readwrite');
          tx.oncomplete = resolve;
          tx.onabort = () => reject(tx.error);
          const store = tx.objectStore('pipelines');
          for (const [recipeKey, recipe] of recipes)
            store.put({ versionKey, titleId, recipeKey, ...recipe });
        });
      } catch (error) { disableCache(error); }
    },
    async translate(gxp, { textureFormats, requireSnapshot = false, digestHex } = {}) {
      if (!(gxp instanceof Uint8Array) || gxp.byteLength < 156 || gxp.byteLength > 16*1024*1024)
        throw new TypeError('Expected GXP bytes (156 bytes to 16 MiB)');
      if (textureFormats !== undefined && (!(textureFormats instanceof Uint32Array) || textureFormats.length !== 32))
        throw new TypeError('textureFormats must be Uint32Array(32): vertex then fragment');
      if (cache) {
        // The caller can reuse its buffers while the digest or lookup is pending.
        if (!digestHex) gxp = new Uint8Array(gxp);
        textureFormats = textureFormats?.slice();
        digestHex ??= await shaderHash(gxp);
        const hit = await readCachedShader(digestHex, textureFormats, requireSnapshot);
        if (hit) return hit;
      }
      const ptr = compiler._malloc(gxp.length);
      const hints = textureFormats ? compiler._malloc(128) : 0;
      if (!ptr || (textureFormats && !hints)) {
        if (ptr) compiler._free(ptr);
        throw new Error('Shader compiler allocation failed');
      }
      let spirv, blendState;
      try {
        compiler.HEAPU8.set(gxp, ptr);
        if (hints) compiler.HEAPU32.set(textureFormats, hints/4);
        const compile = requireSnapshot ? compiler._gxp_compile_snapshot : compiler._gxp_compile;
        if (compile(ptr, gxp.length, hints))
          throw new Error(compiler.UTF8ToString(compiler._gxp_error()));
        const start = compiler._gxp_output_data(), length = compiler._gxp_output_size();
        spirv = compiler.HEAPU8.slice(start, start+length);
        blendState = compiler._gxp_output_blend_state() >>> 0;
      } finally { compiler._free(ptr); if (hints) compiler._free(hints); }
      // Fresh, isolated in-memory filesystem and Naga instance per invocation.
      // No host filesystem, environment, or inherited WASI descriptors exposed.
      const result = new File([]), stdout = new File([]), stderr = new File([]);
      const wasi = new WASI(['naga', '--keep-coordinate-space', 'input.spv', 'output.wgsl'], [], [
        new OpenFile(new File([])), new OpenFile(stdout), new OpenFile(stderr),
        new PreopenDirectory('.', new Map([['input.spv', new File(spirv)], ['output.wgsl', result]])),
      ]);
      nagaModule ??= WebAssembly.compile(nagaBytes).then(module => {
        nagaBytes = null;
        return module;
      }, error => {
        nagaModule = null;
        throw error;
      });
      const instance = await WebAssembly.instantiate(await nagaModule, { wasi_snapshot_preview1: wasi.wasiImport });
      const exit = wasi.start(instance);
      const wgsl = decoder.decode(result.data);
      if (exit !== 0 || !wgsl.trim()) throw new Error(`Naga failed (${exit}): ${decoder.decode(stderr.data)}${decoder.decode(stdout.data)}`);
      if (cache) {
        // Persist both outputs so hits preserve the adapter's public API.
        try {
          const tx = cache.transaction('shaders', 'readwrite');
          tx.onerror = () => disableCache(tx.error);
          tx.onabort = () => disableCache(tx.error);
          tx.objectStore('shaders').put({ spirv, wgsl, blendState }, shaderKey(digestHex, textureFormats, requireSnapshot));
        } catch (error) { disableCache(error); }
      }
      return { spirv, wgsl, blendState, translation };
    },
  };
}
