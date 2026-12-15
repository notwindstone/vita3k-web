// Unit tests for browser/web/zip.js and browser/web/content_cache.js.
// Fixture zips are built with python3 zipfile; OPFS is an in-memory fake.
// Run: node browser/tests/zip_content_test.mjs
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { readFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const dir = join(tmpdir(), 'vita3k-zip-test');
mkdirSync(dir, { recursive: true });
const pkg = join(dir, 'game.zip');           // app/<id>/… (no device root)
const prefixed = join(dir, 'prefixed.zip');  // wrapper/ux0/app/<id>/…
const other = join(dir, 'other.zip');        // a different title entirely
const noapp = join(dir, 'noapp.zip');        // nothing that looks like a game
const withFirmware = join(dir, 'firmware.zip'); // whole Vita tree (ux0/ + os0/)
const bareZip = join(dir, 'bare.zip');          // bare .vpk: root is the app dir
const nosfoZip = join(dir, 'nosfo.zip');        // root files, but no param.sfo
const badsfoZip = join(dir, 'badsfo.zip');      // unreadable param.sfo
const expectPath = join(dir, 'expect.json');

const fixture = `
import json, random, zipfile
random.seed(42)
# A bare ux0 tree: the app plus firmware side by side (no device root for the
# app files, exactly how the Limbo dump and most homebrew zips are packed).
base = {
  'app/TEST00001/eboot.bin': random.randbytes(1024),
  'app/TEST00001/data/blob.bin': random.randbytes(2 * 1024 * 1024),
  'app/TEST00001/empty.txt': b'',
  'app/TEST00001/donn\\u00e9es.bin': random.randbytes(65536),
  'os0/kd/boot.bin': random.randbytes(4096),
  'os0/kd/stored.bin': random.randbytes(8192),
}
with zipfile.ZipFile(r'${pkg}', 'w', zipfile.ZIP_DEFLATED) as z:
    for name, data in base.items():
        method = zipfile.ZIP_STORED if name.endswith('stored.bin') else zipfile.ZIP_DEFLATED
        z.writestr(name, data, compress_type=method)
    z.writestr('__MACOSX/._junk', b'junk')
    z.writestr('app/TEST00001/.DS_Store', b'junk')
    z.writestr('../evil.txt', b'evil')
with zipfile.ZipFile(r'${prefixed}', 'w', zipfile.ZIP_DEFLATED) as z:
    for name, data in base.items():
        z.writestr('pkg/' + name, data)
with zipfile.ZipFile(r'${other}', 'w', zipfile.ZIP_DEFLATED) as z:
    z.writestr('app/OTHER0001/eboot.bin', random.randbytes(555))
with zipfile.ZipFile(r'${noapp}', 'w', zipfile.ZIP_DEFLATED) as z:
    z.writestr('readme.txt', b'nothing to see')
    z.writestr('assets/thing.bin', random.randbytes(64))
with zipfile.ZipFile(r'${withFirmware}', 'w', zipfile.ZIP_DEFLATED) as z:
    for name, data in base.items():
        z.writestr(name if name.startswith('os0/') else 'ux0/' + name, data)
    z.writestr('vs0/sys/external/libhttp.suprx', random.randbytes(2048))
def make_sfo(title_id):
    import struct
    pairs = [(b'TITLE_ID', title_id)]
    n = len(pairs)
    key_start = 20 + 16 * n
    keys = b''.join(k + b'\\0' for k, _ in pairs)
    data_start = key_start + len(keys)
    out = [struct.pack('<4sIIII', b'\\0PSF', 0x101, key_start, data_start, n)]
    off, data = 0, b''
    for i, (k, v) in enumerate(pairs):
        out.append(struct.pack('<HHIII', sum(len(kk) + 1 for kk, _ in pairs[:i]), 0x0204, len(v), len(v), off))
        data += v
        off += len(v)
    return b''.join(out) + keys + data
with zipfile.ZipFile(r'${bareZip}', 'w', zipfile.ZIP_DEFLATED) as z:
    z.writestr('sce_sys/param.sfo', make_sfo(b'BARE00001\\0'))
    z.writestr('eboot.bin', random.randbytes(512))
    z.writestr('data/x.bin', random.randbytes(1024))
with zipfile.ZipFile(r'${nosfoZip}', 'w', zipfile.ZIP_DEFLATED) as z:
    z.writestr('eboot.bin', random.randbytes(512))
with zipfile.ZipFile(r'${badsfoZip}', 'w', zipfile.ZIP_DEFLATED) as z:
    z.writestr('sce_sys/param.sfo', b'not a param sfo file at all........')
    z.writestr('eboot.bin', random.randbytes(512))
with open(r'${expectPath}', 'w') as f:
    f.write(json.dumps([{'n': n, 's': len(d), 'head': list(d[:8])} for n, d in base.items()]))
`;
const run = spawnSync('python3', ['-c', fixture], { encoding: 'utf8' });
if (run.status !== 0) throw new Error('python fixture failed: ' + run.stderr);
const expected = JSON.parse(readFileSync(expectPath, 'utf8'));

const zip = await import('../web/zip.js');
const cache = await import('../web/content_cache.js');

// --- zip reader ---
assert.equal(zip.zipCrc32(new TextEncoder().encode('123456789')), 0xCBF43926);
const blob = new Blob([readFileSync(pkg)]);
const entries = await zip.listZipEntries(blob);
const byName = new Map(entries.map((e) => [e.name, e]));
assert.equal(byName.get('os0/kd/stored.bin').method, 0);
assert.equal(byName.get('app/TEST00001/data/blob.bin').method, 8);
for (const { n, s, head } of expected) {
  const bytes = await zip.extractZipEntry(blob, byName.get(n));
  assert.equal(bytes.byteLength, s, n);
  assert.deepEqual(Array.from(bytes.subarray(0, 8)), head, n);
}
// Path safety and junk.
assert.equal(zip.normalizeEntryPath('../evil.txt'), null);
assert.equal(zip.normalizeEntryPath('/abs.txt'), null);
assert.equal(zip.normalizeEntryPath('a/./b'), null);
assert.equal(zip.normalizeEntryPath('a//b'), null);
assert.equal(zip.normalizeEntryPath('__MACOSX/._junk'), null);
assert.equal(zip.normalizeEntryPath('app/TEST00001/.DS_Store'), null);
await assert.rejects(zip.listZipEntries(new Blob([new Uint8Array(10)])), /not a zip archive/);
await assert.rejects(zip.listZipEntries(new Blob([readFileSync(pkg).subarray(0, 100)])), /not a zip archive|truncated|corrupt/);

// --- the package names its own title ---
const contents = await cache.packageContents(blob);
assert.equal(contents.title, 'TEST00001');
assert.equal(contents.app, 'TEST00001');
const shipped = new Map(contents.files.map((f) => [f.path, f.size]));
assert.equal(shipped.get('ux0/app/TEST00001/eboot.bin'), 1024);
assert.equal(shipped.get('ux0/app/TEST00001/data/blob.bin'), 2 * 1024 * 1024);
assert.equal(shipped.get('os0/kd/boot.bin'), 4096, 'firmware in a package keeps its device root');
assert.equal(shipped.get('os0/kd/stored.bin'), 8192);
assert.equal(shipped.has('__MACOSX/._junk'), false);
assert.equal(shipped.has('../evil.txt'), false);
assert.equal(shipped.has('ux0/app/TEST00001/.DS_Store'), false, 'junk is dropped from the shipped set');

// A wrapper folder around ux0/ is stripped the same way.
const prefixedContents = await cache.packageContents(new Blob([readFileSync(prefixed)]));
assert.equal(prefixedContents.title, 'TEST00001');
assert.deepEqual([...prefixedContents.files.map((f) => f.path)].sort(), [...shipped.keys()].sort());

// A different title is read from its own directory; whole-tree archives keep
// both ux0/ and os0/ roots.
assert.equal((await cache.packageContents(new Blob([readFileSync(other)]))).title, 'OTHER0001');
const tree = await cache.packageContents(new Blob([readFileSync(withFirmware)]));
assert.ok(tree.files.some((f) => f.path === 'vs0/sys/external/libhttp.suprx'));
assert.ok(tree.files.some((f) => f.path === 'ux0/app/TEST00001/eboot.bin'));
assert.ok(!tree.files.some((f) => f.path.startsWith('ux0/os0/')), 'device roots are not re-rooted under ux0');

// Not a game package at all.
await assert.rejects(cache.packageContents(new Blob([readFileSync(noapp)])), /no game found/);
// Bare .vpk: no app/ folder, the title id comes from sce_sys/param.sfo and
// the root becomes the title's ux0/app/<id> tree.
const bareContents = await cache.packageContents(new Blob([readFileSync(bareZip)]));
assert.equal(bareContents.title, 'BARE00001');
assert.deepEqual(bareContents.files.map((f) => f.path).sort(),
  ['ux0/app/BARE00001/data/x.bin', 'ux0/app/BARE00001/eboot.bin', 'ux0/app/BARE00001/sce_sys/param.sfo']);
// Without a readable param.sfo there is nothing to name the title after.
await assert.rejects(cache.packageContents(new Blob([readFileSync(nosfoZip)])), /no game found/);
await assert.rejects(cache.packageContents(new Blob([readFileSync(badsfoZip)])), /cannot read the title id/);
await assert.rejects(cache.packageContents(new Blob([new Uint8Array(64)])), /not a zip archive/);

// --- OPFS cache ---
function makeFakeOPFS({ sync = false, fail = false, beforeRead, beforeWrite, beforeClose, locked } = {}) {
  const files = new Map(), dirs = new Set(['']);
  const handleFor = (p) => ({
    kind: 'file',
    async getFile() {
      if (!files.has(p)) throw new DOMException('missing', 'NotFoundError');
      beforeRead?.(p);
      const bytes = files.get(p);
      return {
        size: bytes.byteLength,
        async arrayBuffer() { return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength); },
        async text() { return new TextDecoder().decode(bytes); },
      };
    },
    createWritable: sync ? undefined : async () => {
      const chunks = [];
      const write = async (data) => {
        await beforeWrite?.(p);
        if (fail) throw new DOMException('quota', 'QuotaExceededError');
        chunks.push(data);
      };
      const stream = new WritableStream({
        write,
        async close() { await beforeClose?.(p); files.set(p, new Uint8Array(await new Blob(chunks).arrayBuffer())); },
      });
      return Object.assign(stream, { write });
    },
    async createSyncAccessHandle() {
      return {
        truncate(length) { files.set(p, files.get(p).slice(0, length)); },
        write(data) {
          files.set(p, data.slice());
          return fail ? 0 : data.length;
        },
        flush() {}, close() {},
      };
    },
  });
  const makeDir = (path) => ({
    kind: 'directory',
    async getDirectoryHandle(name, { create } = {}) {
      const p = path ? `${path}/${name}` : name;
      if (!dirs.has(p)) {
        if (!create) throw new DOMException('missing', 'NotFoundError');
        dirs.add(p);
      }
      return makeDir(p);
    },
    async getFileHandle(name, { create } = {}) {
      const p = path ? `${path}/${name}` : name;
      if (!files.has(p)) {
        if (!create) throw new DOMException('missing', 'NotFoundError');
        files.set(p, new Uint8Array(0));
      }
      return handleFor(p);
    },
    async *entries() {
      const prefix = path ? path + '/' : '';
      const names = new Set();
      for (const key of [...files.keys(), ...dirs]) {
        if (!key.startsWith(prefix) || key === path) continue;
        names.add(key.slice(prefix.length).split('/')[0]);
      }
      for (const name of [...names].sort()) {
        const child = prefix + name;
        yield [name, dirs.has(child) ? makeDir(child) : handleFor(child)];
      }
    },
    async removeEntry(name, { recursive } = {}) {
      const p = path ? `${path}/${name}` : name;
      if (p === locked) throw new DOMException('locked', 'NoModificationAllowedError');
      if (files.has(p)) { files.delete(p); return; }
      if (dirs.has(p)) {
        const kids = [...files.keys(), ...dirs].filter((k) => k !== p && k.startsWith(p + '/'));
        if (kids.length && !recursive) throw new DOMException('not empty', 'InvalidModificationError');
        for (const k of [...files.keys()]) if (k === p || k.startsWith(p + '/')) files.delete(k);
        for (const k of [...dirs]) if (k === p || k.startsWith(p + '/')) dirs.delete(k);
        return;
      }
      throw new DOMException('missing', 'NotFoundError');
    },
  });
  return { files, async getDirectory() { return makeDir(''); } };
}
Object.defineProperty(globalThis, 'navigator', { value: { storage: makeFakeOPFS() }, configurable: true });
assert.equal(cache.contentCacheSupported(), true);
assert.equal(cache.cacheKeyFor('PCSE00268', 'PCSE00268'), 'PCSE00268/PCSE00268');

// AOT images are keyed by title and runtime, independently of package metadata.
const wasm = Uint8Array.of(0, 97, 115, 109, 1, 0, 0, 0);
const title = contents.title;
async function readAot(title, variant) {
  const cached = await cache.aotCacheRead(title, variant);
  if (!cached) return null;
  assert.deepEqual(cached.digest, new Uint8Array(await crypto.subtle.digest('SHA-256', cached.bytes)));
  return cached.bytes;
}
const { removeTitle } = await import('../web/library.js');
const storage = navigator.storage;
navigator.storage = undefined;
assert.equal(await readAot(title, 'mt'), null);
for (const sync of [false, true]) {
  navigator.storage = makeFakeOPFS({ sync });
  assert.equal(await readAot(title, 'mt'), null);
  const large = new Uint8Array(8 * 1024 * 1024 + 1).fill(42);
  await cache.aotCacheWrite(title, 'wasm32-sparse', large);
  await cache.aotCacheWrite(title, 'wasm64-direct', wasm);
  await cache.aotCacheWrite(title, 'mt', wasm.subarray(0, 4));
  await assert.rejects(WebAssembly.compile(await readAot(title, 'mt')), WebAssembly.CompileError);
  await cache.aotCacheWrite(title, 'mt', wasm);
  await WebAssembly.compile(await readAot(title, 'mt'));
  assert.deepEqual(await readAot(title, 'wasm32-sparse'), large);
  assert.deepEqual(await readAot(title, 'wasm64-direct'), wasm);
  assert.deepEqual(await cache.listCachedTitles(), []);
  await cache.cacheClear(cache.cacheKeyFor(title, title) + cache.SERVER_SUFFIX);
  assert.deepEqual(await readAot(title, 'mt'), wasm);
  await cache.aotCacheWrite('OTHER0001', 'mt', wasm);
  await removeTitle(title);
  assert.equal(await readAot(title, 'mt'), null);
  assert.equal(await readAot(title, 'wasm64-direct'), null);
  assert.deepEqual(await readAot('OTHER0001', 'mt'), wasm);
  await cache.aotCacheClear('OTHER0001');
  await cache.aotCacheWrite('..', '../mt', wasm);
  assert.deepEqual([...navigator.storage.files.keys()], ['vita3k-aot/_/.._mt.aot.wasm', 'vita3k-aot/_/.._mt.aot.sha256']);
  const sidecar = 'vita3k-aot/_/.._mt.aot.sha256';
  navigator.storage.files.set(sidecar, new Uint8Array(31));
  assert.equal(await readAot('..', '../mt'), null);
  navigator.storage.files.delete(sidecar);
  assert.equal(await readAot('..', '../mt'), null);
  navigator.storage = makeFakeOPFS({ sync, fail: true });
  await assert.rejects(cache.aotCacheWrite(title, 'mt', wasm), /quota|incomplete AOT write/);
  assert.equal(await readAot(title, 'mt'), null);
  assert.equal(navigator.storage.files.size, 0);
}
navigator.storage = makeFakeOPFS({ beforeWrite(path) {
  if (path.endsWith('.sha256')) throw new DOMException('quota', 'QuotaExceededError');
} });
await assert.rejects(cache.aotCacheWrite(title, 'mt', wasm), /quota/);
assert.equal(navigator.storage.files.size, 0);
navigator.storage = makeFakeOPFS({ locked: `vita3k-aot/${title}` });
await cache.aotCacheWrite(title, 'mt', wasm);
await cache.writeSave(title, 'slot.bin', wasm);
assert.equal((await cache.readSaves(title)).length, 1);
await removeTitle(title, title, { withSaves: true });
assert.deepEqual(await cache.readSaves(title), []);
assert.deepEqual(await readAot(title, 'mt'), wasm);
navigator.storage = storage;

// Unpacking stores every shipped file under the package's own key.
const key = cache.cacheKeyFor(contents.title, contents.app);
const progress = [];
const result = await cache.unpackPackageToCache(blob, key,
  (done, total, path) => progress.push([done, total, path]));
assert.equal(result.title, 'TEST00001');
assert.equal(result.files, contents.files.length);
assert.deepEqual(progress.filter(([done, , path]) => contents.files[done - 1]?.path === path),
  contents.files.map(({ path }, i) => [i + 1, contents.files.length, path]));
const manifest = await cache.cacheReadManifest(key);
assert.equal(manifest.files.length, contents.files.length);
for (const file of contents.files) {
  const bytes = await cache.cacheReadFile(key, file.path);
  assert.ok(bytes && bytes.byteLength === file.size, file.path);
}
assert.equal(await cache.cacheReadFile(key, 'ux0/app/TEST00001/nope.bin'), null);

// The stored manifest is what a boot trusts: path+size index, nothing else.
assert.equal(cache.cacheIndexFor(manifest.files, manifest.files).size, contents.files.length);
assert.equal(cache.cacheIndexFor(manifest.files, [{ path: 'ux0/app/TEST00001/eboot.bin', size: 999 }]).size, 0);
assert.equal(cache.cacheIndexFor(null, manifest.files).size, 0);
// Server files carry a version: a stored copy needs the same one (restaged files refetch).
assert.equal(cache.cacheIndexFor([{ path: 'a', size: 4, version: 7 }], [{ path: 'a', size: 4, version: 7 }]).size, 1);
assert.equal(cache.cacheIndexFor([{ path: 'a', size: 4, version: 7 }], [{ path: 'a', size: 4, version: 8 }]).size, 0);
assert.equal(cache.cacheIndexFor([{ path: 'a', size: 4 }], [{ path: 'a', size: 4, version: 8 }]).size, 0);
assert.equal(cache.cacheIndexFor([{ path: 'a', size: 4, version: 7 }], [{ path: 'a', size: 4 }]).size, 1);
// The bare layout unpacks under the title id from param.sfo (needs OPFS).
assert.equal((await cache.unpackPackageToCache(new Blob([readFileSync(bareZip)]),
  cache.cacheKeyFor('BARE00001', 'BARE00001'), () => {})).files, 3);
assert.ok(await cache.cacheReadFile(cache.cacheKeyFor('BARE00001', 'BARE00001'), 'ux0/app/BARE00001/eboot.bin'));

// The picker lists what this browser holds.
const listed = await cache.listCachedTitles();
assert.deepEqual(listed.map((entry) => [entry.title, entry.files]),
  [['BARE00001', 3], ['TEST00001', contents.files.length]]);

// Each title keeps its own namespace: a second package under a different
// key leaves the first untouched, and both show up in the picker's list.
const otherBlob = new Blob([readFileSync(other)]);
const otherKey = cache.cacheKeyFor('OTHER0001', 'OTHER0001');
await cache.unpackPackageToCache(otherBlob, otherKey, () => {});
assert.ok(await cache.cacheReadFile(key, 'ux0/app/TEST00001/eboot.bin'), 'other title did not clobber this one');
assert.ok(await cache.cacheReadFile(otherKey, 'ux0/app/OTHER0001/eboot.bin'));
assert.deepEqual((await cache.listCachedTitles()).map((entry) => entry.title), ['BARE00001', 'OTHER0001', 'TEST00001']);

// Re-uploading under the same key replaces its content: no stale files.
await cache.unpackPackageToCache(otherBlob, key, () => {});
assert.equal(await cache.cacheReadFile(key, 'ux0/app/TEST00001/eboot.bin'), null, 'replaced by the new package');
assert.equal(await cache.cacheReadFile(key, 'ux0/app/TEST00001/data/blob.bin'), null);
assert.ok(await cache.cacheReadFile(key, 'ux0/app/OTHER0001/eboot.bin'));

// A corrupt/truncated archive fails before touching what is already stored.
const before = await cache.cacheReadManifest(key);
await assert.rejects(
  cache.unpackPackageToCache(new Blob([readFileSync(pkg).subarray(0, 2048)]), key, () => {}),
  /not a zip archive|truncated|corrupt/);
assert.deepEqual(await cache.cacheReadManifest(key), before, 'a rejected upload changes nothing');

// Session and worker integration with in-memory OPFS.
const { createSession } = await import('../web/vita_session.js');
const patch = { path: `patch/${title}.txt`, size: 2, version: 1 };
const original = { self: globalThis.self, Worker: globalThis.Worker, fetch: globalThis.fetch, window: globalThis.window };
globalThis.window = {};
navigator.gpu = {};
let worker;
globalThis.Worker = class {
  constructor(url) { this.url = url; worker = this; }
  terminate() { this.terminated = true; }
};

// Exercise both ends of the staging protocol with the real worker and a
// minimal Emscripten module. The guest sees only what reaches MEMFS.
writeFileSync(join(dir, 'vita3k_web_jit.js'), 'export default options => Object.assign(self.runtime, options);');
let bootNumber = 0;
async function boot(files, { fromServer = true, run, session, onManifest, unavailable } = {}) {
  session ??= createSession({ settings: { present: 'readback', memory: 'w32', buildAot: '1' } });
  const staged = new Map(), downloads = [], logs = [];
  const started = Promise.withResolvers();
  session.on('log', line => logs.push(line));
  session.on('running', started.resolve);
  await session.start({ title, app: title, fromServer, query: '' });
  session.on('stopped', () => started.reject(new Error(logs.join('\n'))));
  globalThis.fetch = async url => {
    if (url.endsWith('manifest.json')) {
      onManifest?.();
      return Response.json(files);
    }
    if (url.endsWith('.wasm')) return new Response(wasm);
    const { pathname, search } = new URL(url);
    const file = files.find(file => pathname.endsWith('/stage/' + file.path));
    assert.equal(search, Number.isSafeInteger(file.version) ? `?v=${file.version}` : '');
    downloads.push(file.path);
    if (file.path === unavailable) return new Response(null, { status: 503 });
    return new Response(new Uint8Array(file.size).fill(file.version));
  };
  const runtime = {
    vita3kMemoryModel: 'wasm32-sparse',
    FS: { mkdirTree() {}, createFile() { return {}; }, writeFile(path, bytes) { staged.set(path.slice('/vita/'.length), bytes); } },
    _vita3k_web_set_app_paths() {}, _vita3k_web_set_license_key() {}, ccall() {},
    _vita3k_web_run_app() { run?.(runtime); },
  };
  globalThis.self = {
    location: { href: pathToFileURL(join(dir, 'worker.js')).href + new URL(worker.url).search },
    runtime,
    postMessage(data) { if (!worker.terminated) worker.onmessage({ data }); },
  };
  worker.postMessage = data => {
    if (data.type === 'run-app') delete runtime.FS; // No save watcher in the fixture.
    self.onmessage({ data });
  };
  await import(`../web/worker.js?boot=${++bootNumber}`);
  await started.promise;
  await new Promise(setImmediate);
  return { session, staged, downloads, logs };
}

const serverKey = key + cache.SERVER_SUFFIX;
const paths = ['eboot.bin', 'data.bin'].map(name => `ux0/app/${title}/${name}`);
const serverFiles = version => paths.map(path => ({ path, version, size: 2 }));
let failPath;
navigator.storage = makeFakeOPFS({ beforeWrite(path) {
  if (failPath && path.endsWith('/' + failPath)) throw new DOMException('quota', 'QuotaExceededError');
} });
async function serverBoot(version, expectedDownloads) {
  const files = serverFiles(version);
  const { session, staged, downloads } = await boot([...files, { path: 'lazy.bin', version, size: 1 << 28 }]);
  session.dispose();
  assert.deepEqual(downloads, expectedDownloads);
  for (const file of files) {
    assert.deepEqual(staged.get(file.path), Uint8Array.of(version, version));
    if (file.path !== failPath) assert.deepEqual(await cache.cacheReadFile(serverKey, file.path), staged.get(file.path));
  }
  assert.deepEqual((await cache.cacheReadManifest(serverKey)).files, files.filter(file => file.path !== failPath));
}
// A failed first commit must leave a miss, not an unreadable empty manifest.
failPath = 'manifest.json';
const first = await boot(serverFiles(1));
first.session.dispose();
assert.match(first.logs.join('\n'), /manifest write failed.*QuotaExceededError/);
assert.equal(await cache.cacheReadManifest(serverKey, { throwOnError: true }), null);
failPath = undefined;
for (const version of [1, 2, 1]) {
  await serverBoot(version, paths);
  await serverBoot(version, []);
}
failPath = paths[1];
await serverBoot(2, paths);
assert.deepEqual(await cache.cacheReadFile(serverKey, paths[0]), Uint8Array.of(2, 2));
failPath = undefined;
await serverBoot(1, paths);

// If revoking an old manifest fails, no new bytes may replace its files.
failPath = 'manifest.json';
const blocked = await boot(serverFiles(2));
blocked.session.dispose();
assert.match(blocked.logs.join('\n'), /manifest write failed.*QuotaExceededError/);
assert.deepEqual((await cache.cacheReadManifest(serverKey)).files, serverFiles(1));
failPath = undefined;
await serverBoot(1, []);

// A matching manifest entry without its file isn't a hit. Keep the
// untouched file when repairing its missing neighbor runs out of space.
failPath = paths[1];
assert.ok(navigator.storage.files.delete(`vita3k-content/${serverKey}/${failPath}`));
await serverBoot(1, [paths[1]]);
failPath = undefined;
await serverBoot(1, [paths[1]]);

// A transient read failure must not turn a package into a patch-only cache.
function failManifestReadOnce(key) {
  let pending = true;
  return path => {
    if (pending && path === `vita3k-meta/${key}/manifest.json`) {
      pending = false;
      throw new DOMException('unreadable', 'NotReadableError');
    }
  };
}
navigator.storage = makeFakeOPFS({ beforeRead: failManifestReadOnce(key) });
await cache.unpackPackageToCache(blob, key);
const unreadable = await boot([patch], { fromServer: false });
unreadable.session.dispose();
assert.deepEqual(await cache.cacheReadManifest(key), manifest);
assert.deepEqual(await cache.listCachedTitles(), [result]);
assert.equal(await cache.cacheReadFile(key, patch.path), null);
assert.match(unreadable.logs.join('\n'), /manifest read failed.*NotReadableError/);
const recovered = await boot([{ path: patch.path, size: patch.size }], { fromServer: false });
recovered.session.dispose();
assert.deepEqual(recovered.downloads, [patch.path]);
assert.deepEqual(recovered.staged.get(paths[0]), await cache.cacheReadFile(key, paths[0]));

// A server update can run from downloads without disturbing the unreadable copy.
navigator.storage = makeFakeOPFS({ beforeRead: failManifestReadOnce(serverKey) });
for (const path of paths) await cache.cacheWriteFile(serverKey, path, Uint8Array.of(1, 1));
await cache.cacheWriteManifest(serverKey, serverFiles(1));
const update = await boot(serverFiles(2));
update.session.dispose();
assert.deepEqual((await cache.cacheReadManifest(serverKey)).files, serverFiles(1));
for (const path of paths) {
  assert.deepEqual(update.staged.get(path), Uint8Array.of(2, 2));
  assert.deepEqual(await cache.cacheReadFile(serverKey, path), Uint8Array.of(1, 1));
}
assert.match(update.logs.join('\n'), /manifest read failed.*NotReadableError/);
await serverBoot(1, []);

// Staging can finish before either the download or its final manifest closes.
for (const held of [paths[0], 'manifest.json']) for (const dispose of [false, true]) {
  const closing = Promise.withResolvers(), release = Promise.withResolvers();
  const requested = Promise.withResolvers();
  let armed = false, pending = false, readBeforeClose = false;
  navigator.storage = makeFakeOPFS({
    beforeRead(path) {
      if (pending && path === `vita3k-meta/${serverKey}/manifest.json`) readBeforeClose = true;
    },
    async beforeClose(path) {
      if (armed && path.endsWith('/' + held)) {
        armed = false;
        pending = true;
        closing.resolve();
        await release.promise;
        pending = false;
      }
    },
  });
  if (held !== 'manifest.json') await serverBoot(1, paths);
  armed = true;
  const { session } = await boot(serverFiles(2));
  await closing.promise;
  if (dispose) session.dispose();
  else session.stop();
  assert.ok(worker.terminated && !session.active);
  const restart = boot(serverFiles(1), { session: dispose ? undefined : session, onManifest: requested.resolve });
  await requested.promise;
  await new Promise(setImmediate);
  release.resolve();
  const relaunched = await restart;
  relaunched.session.dispose();
  assert.equal(readBeforeClose, false, `relaunch read OPFS while ${held} was pending`);
  assert.deepEqual(relaunched.downloads, paths);
  for (const path of paths) assert.deepEqual(relaunched.staged.get(path), Uint8Array.of(1, 1));
  await serverBoot(1, []);
}

// Server firmware can shadow bundled firmware for this launch only. Even
// a patch downloaded before a failed firmware fetch must leave no trace.
const writes = [];
navigator.storage = makeFakeOPFS({ beforeWrite: path => writes.push(path) });
await cache.unpackPackageToCache(blob, key);
const bundled = manifest.files.find(file => file.path === 'os0/kd/boot.bin');
const overlay = { ...bundled, version: 7 };
const originalBytes = await cache.cacheReadFile(key, bundled.path);
const firmware = { path: 'os0/kd/system.bin', size: 2 };
await cache.cacheWriteFile(cache.FIRMWARE_KEY, firmware.path, Uint8Array.of(3, 4));
await cache.cacheWriteManifest(cache.FIRMWARE_KEY, [firmware]);
writes.length = 0;
const failed = createSession({ settings: { present: 'readback', memory: 'w32' } });
try {
  await assert.rejects(boot([patch, overlay], { session: failed, fromServer: false, unavailable: overlay.path }),
    /staged fetch failed \(503\): os0\/kd\/boot.bin/);
} finally {
  failed.dispose();
}
await new Promise(setImmediate);
assert.deepEqual(await cache.cacheReadManifest(key), manifest);
assert.deepEqual(await cache.cacheReadFile(key, bundled.path), originalBytes);
assert.equal(await cache.cacheReadFile(key, patch.path), null);

for (const files of [[patch, overlay], [patch]]) {
  const { session, downloads, staged } = await boot(files, { fromServer: false });
  session.dispose();
  assert.deepEqual(downloads, files.map(file => file.path));
  assert.deepEqual(staged.get(patch.path), Uint8Array.of(1, 1));
  assert.deepEqual(staged.get(firmware.path), Uint8Array.of(3, 4));
  for (const file of manifest.files) {
    const expected = file === bundled && files.includes(overlay)
      ? new Uint8Array(file.size).fill(overlay.version) : await cache.cacheReadFile(key, file.path);
    assert.deepEqual(staged.get(file.path), expected);
  }
  assert.deepEqual(await cache.cacheReadManifest(key), manifest);
  assert.deepEqual(await cache.cacheReadFile(key, bundled.path), originalBytes);
  assert.equal(await cache.cacheReadFile(key, patch.path), null);
}
assert.deepEqual(writes, [], 'package staging must never attempt an OPFS write');

// Gate OPFS close so the guest can exit before a write has committed.
for (const outcome of ['exit', 'write failure', 'stop']) {
  const explicit = outcome === 'stop';
  const closing = Promise.withResolvers(), release = Promise.withResolvers();
  navigator.storage = makeFakeOPFS({ async beforeClose(path) {
    if (!path.endsWith('.aot.sha256')) return;
    closing.resolve();
    await release.promise;
    if (outcome === 'write failure') throw new DOMException('quota', 'QuotaExceededError');
  } });
  const { session, logs } = await boot([], { run(runtime) {
    runtime.vita3kOnAotBuilt(wasm);
    if (explicit) globalThis.vita3kWebOnGpuFrame(1, 1, 1);
    else globalThis.vita3kWebOnExit(42);
  } });
  await closing.promise;
  const stopped = Promise.withResolvers();
  let exit;
  session.on('exit', data => { exit = data; });
  session.on('stopped', stopped.resolve);
  assert.ok(session.active && !worker.terminated);
  if (explicit) {
    session.stop();
    assert.ok(worker.terminated && !session.active);
  }
  release.resolve();
  await stopped.promise;
  if (explicit) {
    await new Promise(setImmediate);
    assert.equal(exit, undefined);
  } else {
    assert.equal(exit.exitCode, 42);
    assert.ok(worker.terminated && !session.active);
    if (outcome === 'write failure') {
      assert.match(logs.join('\n'), /AOT cache write failed.*QuotaExceededError/);
      assert.equal(await readAot(title, 'wasm32-sparse'), null);
    } else {
      assert.deepEqual(await readAot(title, 'wasm32-sparse'), wasm);
    }
  }
  session.dispose();
}
Object.assign(globalThis, original);
navigator.storage = storage;

console.log(`PASS: zip reader + package titles (${contents.files.length} files, ` +
  `${(result.bytes / 1048576).toFixed(1)} MiB stored under ${key})`);
