// The static player site (browser/pages/assemble.sh) as a visitor meets it:
// served under a project path by a plain file server that sends no
// cross-origin isolation headers (as GitHub Pages does), firmware and a game
// uploaded through the page, then a threaded boot until frames present.
//
//   PAGES_DIR=<assembled site> PAGES_FIRMWARE_ZIP=<os0+vs0 .zip> PAGES_GAME_ZIP=<game .zip> \
//     node browser/tests/pages_static_chromium.mjs
//
// PAGES_PARAMS (default threads=1) adds query parameters; PAGES_FRAMES (60)
// is how many frames count as a boot; PAGES_DEADLINE_MS (240000) bounds it.
// PLAYWRIGHT_MODULE_URL / PLAYWRIGHT_CHROMIUM_EXECUTABLE select local
// installs; PAGES_GPU=1 uses the hardware adapter. An encrypted (NoNpDrm) game
// package is decrypted on upload: the stored title must hold no sce_pfs/.
// PAGES_LOG=<file> keeps the page and worker console. PAGES_SAVES_ZIP=<zip>
// restores saves before the boot. PAGES_FIRMWARE_ZIP may list several files
// (comma-separated: .PUPs or zips, uploaded in order); a .pkg game reads its
// zRIF from PAGES_ZRIF (the string, or a file holding it). PAGES_PROFILE=<dir> uses an on-disk browser
// profile: storage of a default context lives in memory (large games).
// PAGES_AOT_CACHE=1 checks cold, warm, stale and corrupt images on the same
// origin. Firmware is optional in this mode for self-contained games. The
// threaded switch check needs a game that uses LwMutex during boot (Limbo).
// After the first boot the page reloads and boots again from storage;
// PAGES_RELOAD_PLAYER=<player.js> replaces the site's player before that
// reload (a site update between two visits).
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { createReadStream, appendFileSync, writeFileSync, existsSync, readFileSync, copyFileSync } from 'node:fs';
import { stat } from 'node:fs/promises';
import { extname, join, resolve } from 'node:path';
import { openDiagnostics } from './player_diagnostics.mjs';

const site = resolve(process.env.PAGES_DIR || 'build/pages');
const firmwareZip = process.env.PAGES_FIRMWARE_ZIP, gameZip = process.env.PAGES_GAME_ZIP;
const checkAot = process.env.PAGES_AOT_CACHE === '1';
if ((!firmwareZip && !checkAot) || !gameZip) throw new Error('set PAGES_FIRMWARE_ZIP and PAGES_GAME_ZIP');
const prefix = '/vita3k-web/';
const types = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css',
  '.json': 'application/json', '.wasm': 'application/wasm' };
const server = createServer(async (req, res) => {
  const path = decodeURIComponent(new URL(req.url, 'http://localhost').pathname);
  if (!path.startsWith(prefix) || path.includes('..')) { res.writeHead(404); return res.end(); }
  let file = join(site, path.slice(prefix.length));
  try {
    if ((await stat(file)).isDirectory()) file = join(file, 'index.html');
    const { size } = await stat(file);
    res.writeHead(200, { 'Content-Type': types[extname(file)] || 'application/octet-stream', 'Content-Length': size });
    createReadStream(file).pipe(res);
  } catch { res.writeHead(404); res.end(); }
});
await new Promise((done) => server.listen(0, '127.0.0.1', done));
// The player page; the app at the site's root has its own test (app_chromium.mjs).
const url = `http://127.0.0.1:${server.address().port}${prefix}player.html?${process.env.PAGES_PARAMS ?? 'threads=1'}`;
const wantFrames = Number(process.env.PAGES_FRAMES || 60);
const deadline = Date.now() + Number(process.env.PAGES_DEADLINE_MS || 240000);
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE_URL || 'playwright');
const launchOptions = { headless: true,
  args: process.env.PAGES_GPU === '1' ? ['--enable-unsafe-webgpu', '--enable-gpu', '--enable-features=Vulkan']
    : ['--enable-unsafe-webgpu', '--use-angle=swiftshader', '--enable-features=Vulkan', '--disable-vulkan-surface'],
  ...(process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE ? { executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE } : {}) };
const browser = process.env.PAGES_PROFILE
  ? await chromium.launchPersistentContext(process.env.PAGES_PROFILE, launchOptions)
  : await chromium.launch(launchOptions);
const errors = [];
const logTail = async (page) => {
  await openDiagnostics(page).catch(() => {});
  return page.locator('#log').textContent().then((text) => text.split('\n').slice(-25).join('\n'), () => '');
};
let page;
try {
  page = await (process.env.PAGES_PROFILE ? browser : await browser.newContext()).newPage();
  page.on('pageerror', (error) => errors.push(String(error)));
  if (process.env.PAGES_LOG) {
    writeFileSync(process.env.PAGES_LOG, '');
    page.on('console', (message) => appendFileSync(process.env.PAGES_LOG, message.text() + '\n'));
  }
  if (checkAot || process.env.PAGES_LOG) {
    // Worker log lines reach the page as messages, not console output.
    await page.context().addInitScript(() => {
      const NativeWorker = Worker;
      window.Worker = class extends NativeWorker {
        constructor(...args) {
          super(...args);
          const started = performance.now();
          const probe = window.bootProbe = { log: [], frames: 0 };
          this.addEventListener('message', ({ data }) => {
            if (data.type === 'log') {
              const line = String(data.message ?? data.text ?? '');
              console.log(line);
              if (/AOT|patches for|threaded=|adapter:/.test(line)) probe.log.push(line);
              const counters = /jit profile \d+: .*mutex_take=(\d+) mutex_release=(\d+)/.exec(line);
              if (counters && probe.frames)
                probe.mutex = { take: Number(counters[1]), release: Number(counters[2]) };
              if (line.includes('caching AOT to browser storage')) probe.framesAtWriteStart ??= probe.frames;
            }
            if (data.type === 'ready') probe.runtime = data.diagnostics;
            if (data.type === 'staged') probe.staged = performance.now() - started;
            if (data.type === 'aot-compiled') probe.compiled = data;
            if (data.type === 'vita-frame' || data.type === 'vita-present') {
              probe.last = performance.now() - started;
              probe.first ??= probe.last;
              ++probe.frames;
            }
          });
        }
      };
    });
  }
  await page.goto(url);
  // coi.js installs the header service worker and reloads once.
  await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 30000 });
  await page.waitForFunction(() => document.querySelector('#firmware-state')?.textContent === 'needed');
  assert.equal(await page.locator('#game-title').textContent(), 'No game yet');

  await page.locator('#run').click();
  await page.waitForFunction(() => /Upload the firmware/.test(document.querySelector('#warning')?.textContent ?? '')
    || /Upload the firmware/.test(document.body.innerText));

  for (const firmware of firmwareZip?.split(',') ?? []) {
    await page.locator('#firmware-file').setInputFiles(firmware);
    await page.waitForFunction(() => !document.querySelector('#upload-firmware').disabled, null, { timeout: 300000 });
    assert.match(await page.locator('#firmware-state').textContent(), /^stored/, `${firmware}: ${await page.evaluate(() => document.body.innerText.match(/Upload failed[^\n]*/)?.[0])}`);
  }
  console.log('firmware:', await page.locator('#firmware-state').textContent());

  // The first game reloads the page into ?title=<id>.
  const uploadStarted = Date.now();
  if (process.env.PAGES_ZRIF) {
    const zrif = existsSync(process.env.PAGES_ZRIF) ? readFileSync(process.env.PAGES_ZRIF, 'utf8').trim() : process.env.PAGES_ZRIF;
    page.on('dialog', (dialog) => dialog.type() === 'prompt' ? dialog.accept(zrif) : dialog.accept());
  }
  await Promise.all([page.waitForURL(/[?&]title=/, { timeout: 300000 }), page.locator('#upload-file').setInputFiles(gameZip)]);
  await page.waitForFunction(() => self.crossOriginIsolated);
  const title = new URL(page.url()).searchParams.get('title');
  console.log('game:', title, `stored in ${((Date.now() - uploadStarted) / 1000).toFixed(0)}s`);
  assert.equal(await page.locator('#game-title').textContent() !== 'No game yet', true);
  const stored = await page.evaluate(async (title) => {
    let dir = await navigator.storage.getDirectory();
    for (const part of ['vita3k-meta', title, title]) dir = await dir.getDirectoryHandle(part);
    return JSON.parse(await (await (await dir.getFileHandle('manifest.json')).getFile()).text()).files.map((file) => file.path);
  }, title);
  assert.ok(stored.some((path) => path.endsWith('/eboot.bin')), 'the game is stored');
  assert.ok(!stored.some((path) => path.includes('/sce_pfs/')), 'an encrypted game is stored decrypted');
  console.log('stored:', stored.length, 'files');
  if (process.env.PAGES_SAVES_ZIP) {
    await page.locator('#saves-file').setInputFiles(process.env.PAGES_SAVES_ZIP);
    await page.waitForFunction(() => /Restored \d+ save file/.test(document.body.innerText));
    console.log('saves:', await page.evaluate(() => /Restored \d+ save file\(s\)/.exec(document.body.innerText)?.[0]));
  }

  const variantFor = ({ threaded, memoryModel }, { searchParams }) => {
    const inline = searchParams.get('inlineMutex') !== '0';
    const runtime = threaded ? 'mt' : memoryModel + (inline ? '' : '-noinline');
    const plain = searchParams.get('hleProfile') === '1' || searchParams.get('hleIntrinsics') === '0';
    return plain ? runtime + '-hle' : runtime;
  };
  const cachedVariants = new Set();
  let activeVariant;
  const waitForBoot = predicate => page.waitForFunction(predicate, null, { timeout: Math.max(1000, deadline - Date.now()) });
  const boot = async (label, builds = false, expectFastMutex) => {
    await page.locator('#run').click();
    if (label === 'first boot') {
      await waitForBoot(() => /^\d+ FPS$/.test(document.querySelector('#fps').textContent)
        || /failed|error/i.test(document.querySelector('#status').textContent));
      if (!/failed|error/i.test(await page.locator('#status').textContent())) {
        assert.equal(await page.locator('#diagnostics').getAttribute('open'), null);
        assert.equal(await page.locator('#log').textContent(), '');
        assert.match(await page.locator('#stats').textContent(), /frames=\d+/);
      }
    }
    await openDiagnostics(page);
    await waitForBoot(() => document.querySelector('#log').textContent.trim().length > 0);
    let frames = 0;
    while (Date.now() < deadline) {
      const stats = await page.locator('#stats').textContent();
      frames = Number(/frames=(\d+)/.exec(stats ?? '')?.[1] ?? 0);
      if (frames >= wantFrames) break;
      if (/failed|error/i.test(await page.locator('#status').textContent())) break;
      await page.waitForTimeout(1000);
    }
    console.log(`${label}:`, await page.locator('#status').textContent(), '| stats:', await page.locator('#stats').textContent());
    assert.ok(frames >= wantFrames, `${label}: only ${frames} frames presented\n${await logTail(page)}`);
    if (checkAot) {
      if (builds) await waitForBoot(() => window.bootProbe.log.some(line => line.includes('AOT cached to browser storage')));
      if (expectFastMutex !== undefined) await waitForBoot(() => window.bootProbe.mutex);
      const probe = await page.evaluate(() => window.bootProbe);
      const log = probe.log.join('\n');
      console.log(label, JSON.stringify(probe));
      activeVariant = variantFor(probe.runtime, new URL(page.url()));
      assert.match(log, /AOT on:/);
      if (builds) assert.ok(probe.framesAtWriteStart > 0, 'AOT write must start after the first frame');
      else assert.equal(probe.framesAtWriteStart, undefined);
      if (['PCSB00336', 'PCSE00268'].includes(title) && new URL(page.url()).searchParams.get('patches') !== '0') {
        assert.equal(await page.locator('#game-title').textContent(), 'Limbo');
        assert.ok(log.includes(`patches for ${title}: 2 applied`));
      }
      assert.equal(log.includes('building at load'), builds);
      assert.equal(log.includes('AOT build ok'), builds);
      if (!builds) {
        assert.match(log, /AOT loaded from browser storage/);
        assert.equal(probe.compiled.source, 'storage');
        assert.equal(probe.compiled.downloadMs, 0);
        assert.equal(probe.compiled.path, `${activeVariant}.aot.wasm`);
      }
      cachedVariants.add(activeVariant);
      if (expectFastMutex !== undefined) {
        assert.equal(probe.runtime.threaded, true);
        assert.equal(probe.runtime.inlineMutex, expectFastMutex);
        if (expectFastMutex) assert.ok(probe.mutex.take > 0 && probe.mutex.release > 0, label);
        else assert.deepEqual(probe.mutex, { take: 0, release: 0 }, label);
      }
      if (new URL(page.url()).searchParams.get('threads') === '1') assert.equal(probe.runtime.threaded, true);
      if (label.startsWith('changed patches')) assert.match(log, /AOT REJECTED: guest code .* differs/);
      if (label === 'stale') assert.match(log, /AOT REJECTED: .*magic\/version/);
      if (label === 'corrupt') assert.match(log, /cached AOT compile failed/);
      if (label === 'bit flip') {
        assert.match(log, /cached AOT SHA-256 mismatch/);
        assert.doesNotMatch(log, /AOT loaded from browser storage|AOT REJECTED/);
      }
    }
    return frames;
  };
  await boot('first boot', true);
  // Everything comes from storage the second time: a reload must boot again.
  await page.locator('#stop').click();
  const stoppedStats = await page.locator('#stats').textContent();
  await page.locator('#diagnostics').evaluate(panel => { panel.open = false; });
  await page.waitForTimeout(200); // elapsed is rounded to tenths of a second
  await openDiagnostics(page);
  assert.equal(await page.locator('#stats').textContent(), stoppedStats);
  if (process.env.PAGES_RELOAD_PLAYER) copyFileSync(process.env.PAGES_RELOAD_PLAYER, join(site, 'player.js'));
  await page.reload();
  await page.waitForFunction(() => self.crossOriginIsolated && !document.querySelector('#run').disabled);
  const frames = await boot('after a reload');
  if (checkAot) {
    if (['PCSB00336', 'PCSE00268'].includes(title)) {
      const original = page.url();
      const alternate = new URL(original);
      alternate.searchParams.set('patches', alternate.searchParams.get('patches') === '0' ? '1' : '0');
      for (const url of [alternate.href, original]) {
        await page.locator('#stop').click();
        await page.goto(url);
        await boot(`changed patches ${new URL(url).searchParams.get('patches') ?? 'default'}`, true);
        await page.locator('#stop').click();
        await page.reload();
        await boot('healed patches');
      }
    }
    for (const defect of ['stale', 'corrupt', 'bit flip']) {
      await page.locator('#stop').click();
      await page.evaluate(async ({ title, defect, variant }) => {
        const { aotCacheRead, aotCacheWrite } = await import('./content_cache.js');
        if (defect === 'bit flip') {
          let dir = await navigator.storage.getDirectory();
          for (const part of ['vita3k-aot', title]) dir = await dir.getDirectoryHandle(part);
          const handle = await dir.getFileHandle(`${variant}.aot.wasm`);
          const bytes = new Uint8Array(await (await handle.getFile()).arrayBuffer());
          // The word before the flags is the last exclusive end PC. Its low
          // bit leaves the guest hashes, slot bounds and Wasm code intact.
          bytes[bytes.length - 8] ^= 1;
          if (!WebAssembly.validate(bytes)) throw new Error('bit flip broke the Wasm module');
          const stream = await handle.createWritable();
          await stream.write(bytes);
          await stream.close();
          return;
        }
        if (defect === 'stale') {
          // Keep the original module, memory width and guest hashes intact.
          // The builder emits the metadata as the final custom section.
          const { bytes } = await aotCacheRead(title, variant);
          const [metadata] = WebAssembly.Module.customSections(await WebAssembly.compile(bytes), 'vita3k.aot');
          const header = new DataView(bytes.buffer, bytes.byteOffset + bytes.length - metadata.byteLength);
          if (header.getUint32(0, true) !== 0x544f4156 || header.getUint32(4, true) !== 11)
            throw new Error('expected a v11 AOT image');
          header.setUint32(4, 10, true);
          await aotCacheWrite(title, variant, bytes);
        } else {
          await aotCacheWrite(title, variant, Uint8Array.of(0, 97, 115, 109));
        }
      }, { title, defect, variant: activeVariant });
      await page.reload();
      await boot(defect, true);
      await page.locator('#stop').click();
      await page.reload();
      await boot(`healed ${defect}`);
    }
    {
      const runtime = await page.evaluate(() => window.bootProbe.runtime);
      const { threaded } = runtime;
      const needsBuild = url => !cachedVariants.has(variantFor(runtime, url));
      const original = page.url();
      const alternate = new URL(original);
      alternate.searchParams.set('inlineMutex', alternate.searchParams.get('inlineMutex') === '0' ? '1' : '0');
      const enabled = alternate.searchParams.get('inlineMutex') === '1';
      if (threaded) alternate.searchParams.delete('hleProfile');
      await page.locator('#stop').click();
      await page.goto(alternate.href);
      await boot('switched inlineMutex', needsBuild(alternate), threaded ? enabled : undefined);
      if (!threaded) assert.equal(await page.evaluate(() => window.bootProbe.runtime.inlineMutex), enabled);
      await page.locator('#stop').click();
      await page.reload();
      await boot('reloaded inlineMutex');
      if (threaded) {
        const profiled = new URL(original);
        profiled.searchParams.set('inlineMutex', '1');
        profiled.searchParams.set('hleProfile', '1');
        await page.locator('#stop').click();
        await page.goto(profiled.href);
        await boot('profiled inlineMutex', needsBuild(profiled), false);
        await page.locator('#stop').click();
        await page.reload();
        await boot('reloaded profiled inlineMutex', false, false);
      }
      await page.locator('#stop').click();
      await page.goto(original);
      await boot('original inlineMutex', false, threaded ? runtime.inlineMutex : undefined);
    }
  }
  assert.deepEqual(errors, []);
  console.log(`PASS: static site under ${prefix}, isolated by its service worker, ${title} uploaded, ${frames} frames.`);
} catch (error) {
  if (page) console.error(await logTail(page), '\npage errors:', errors);
  throw error;
} finally {
  await browser.close();
  server.close();
}
