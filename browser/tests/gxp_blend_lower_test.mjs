// Minimal GXP v3 fragment programs. The primary program follows a 32-byte
// varying descriptor at 160. All GXP offsets are relative to their own field.
function fragment(primary, { flags = 0xc1, output = 7, secondary = [] } = {}) {
  const end = 192 + primary.length * 8;
  const bytes = new Uint8Array(end + secondary.length * 8);
  const header = new DataView(bytes.buffer);
  const put = (at, value) => header.setUint32(at, value, true);
  put(0, 0x00505847);
  put(4, 0x03500403);
  put(8, bytes.length);
  put(20, flags);
  put(44, 160 - 44);
  put(48, 4);
  put(52, 4);
  put(56, 1 << 16);
  put(60, primary.length);
  put(64, 192 - 64);
  put(68, secondary.length);
  put(72, end - 72);
  put(76, bytes.length - 76);
  bytes[170] = output;
  bytes[171] = 4;
  [...primary, ...secondary].forEach((word, i) => header.setBigUint64(192 + i * 8, word, true));
  return bytes;
}

function limm(value, bank = 0, reg = 0) {
  const n = BigInt(value >>> 0);
  return 0xfc20000000000000n | (n >> 26n) << 44n | ((n >> 21n) & 31n) << 36n
    | BigInt(bank) << 32n | BigInt(reg) << 21n | (n & 0x1fffffn);
}

function vpck(src, dest, mask = 15) {
  return 0x4000000100000000n | BigInt(src) << 41n | BigInt(dest) << 38n | BigInt(mask) << 34n;
}

function vmov(type, mask, reg = 0) {
  return 0x3800000100000000n | BigInt(type) << 40n | BigInt(mask) << 24n | BigInt(reg) << 18n;
}

function blend(mask, cs, cd, as, ad, cop = 1, aop = 1) {
  return 0x10000002 | mask << 2 | cop << 6 | aop << 9 | cs << 12 | cd << 16 | as << 20 | ad << 24;
}

export function blendFixtures() {
  const source = limm(0x80402860);
  const sop2 = 0x8004000110000000n; // o0 = t0 * 0 + o0 * 0
  const alpha = sop2 | 3n << 38n | 3n << 35n | 1n << 47n | 1n << 43n | 1n << 41n | 1n << 34n;
  const one = 1n << 56n | 1n << 43n;
  const add = sop2 | one | 1n << 47n | 1n << 34n;
  const premult = sop2 | one | 3n << 35n | 1n << 47n | 1n << 41n | 1n << 34n;
  const masked = 0x9004000110000000n | 14n << 43n | 1n << 56n | 1n << 47n;
  const sop3 = 0x8804000110000000n | 5n << 38n | 5n << 35n | 1n << 47n | 1n << 46n;
  const separate = (sop3 & ~(1n << 46n)) | 1n << 14n;
  const branch = 0xf900000000000003n; // P0 skips to the else arm
  const jump = 0xf800000000000002n;
  const test = 0x4800010100038000n; // VTST P0 = t0 == t0, ignored destination bank names o0
  const breakIfP0 = 0xf900000000000002n;
  const back = 0xf8000040000ffffen; // BR -2
  const smlsi = 0xfa10000001010101n;
  const smbo = 0xfb10001000000000n;
  const half = limm(0x34003800);
  const float = limm(0x3f000000);
  const kill = 0xf9300606f0000000n; // KILL if P0
  const nonlinear = sop2 | 1n << 30n | 1n << 38n | 1n << 52n;
  const dead = limm(0x80402860, 1);
  const inverse = add | 1n << 20n;
  const minMax = add | 2n << 18n | 3n << 16n;
  const subtract = add | 1n << 18n | 1n << 16n;
  const reverse = (subtract ^ (1n << 28n)) | 1n << 30n;
  return [
    ['alpha', fragment([source, alpha]), blend(15, 4, 5, 1, 5)],
    ['add', fragment([source, add]), blend(15, 1, 1, 1, 1)],
    ['single SOP', fragment([sop2]), blend(15, 0, 0, 0, 0)],
    ['conditional merge', fragment([branch, source, jump, limm(0x40208030), alpha]), blend(15, 4, 5, 1, 5)],
    ['predicate only', fragment([source, test, alpha]), blend(15, 4, 5, 1, 5)],
    ['SMLSI immediate', fragment([source, smlsi, alpha]), blend(15, 4, 5, 1, 5)],
    ['SMLSI swizzled', fragment([source, smlsi | 1n << 35n, alpha]), 0],
    ['SMBO', fragment([source, smbo, alpha]), 0],
    ['loop before overwrite', fragment([source, test, breakIfP0, back, dead]), 0],
    ['premultiplied', fragment([source, premult]), blend(15, 1, 5, 1, 5)],
    ['masked RGB', fragment([source, masked]), blend(7, 1, 1, 1, 1)],
    ['SOP3', fragment([source, sop3]), blend(15, 4, 5, 1, 5)],
    ['SOP3 separate factor', fragment([source, limm(0x43000000, 0, 1), separate]), blend(15, 4, 5, 0, 5)],
    ['destination alpha', fragment([source, sop2 | 4n << 38n | 1n << 43n]), blend(15, 8, 0, 1, 0)],
    ['destination color', fragment([source, sop2 | 2n << 38n | 1n << 43n]), blend(15, 6, 0, 1, 0)],
    ['complement', fragment([source, inverse]), blend(15, 1, 1, 1, 1)],
    ['min/max', fragment([source, minMax]), blend(15, 1, 1, 1, 1, 4, 5)],
    ['subtract', fragment([source, subtract]), blend(15, 1, 1, 1, 1, 2, 2)],
    ['reverse subtract', fragment([source, reverse]), blend(15, 1, 1, 1, 1, 3, 3)],
    ['dead', fragment([dead]), 1],
    ['VPCK O8 source', fragment([source, vpck(2, 0)]), 0],
    ['VPCK U8', fragment([source, vpck(0, 0)]), 1],
    ['VPCK U8 partial', fragment([source, vpck(0, 0, 7)]), 0],
    ['VPCK F16', fragment([half, vpck(5, 5)], { output: 1 }), 1],
    ['VPCK F16 partial', fragment([half, vpck(5, 5, 3)], { output: 1 }), 0],
    ['VPCK F32', fragment([float, vpck(6, 6)], { output: 0 }), 1],
    ['VPCK F32 partial', fragment([float, vpck(6, 6, 3)], { output: 0 }), 0],
    ['VMOV INT32', fragment([source, vmov(2, 1)]), 1],
    ['VMOV F16', fragment([half, vmov(4, 5)], { output: 1 }), 1],
    ['VMOV F16 partial', fragment([half, vmov(4, 1)], { output: 1 }), 0],
    ['VMOV F32', fragment([float, vmov(5, 3), vmov(5, 3, 1)], { output: 0 }), 1],
    ['VMOV F32 partial', fragment([float, vmov(5, 3), vmov(5, 1, 1)], { output: 0 }), 0],
    ['dead both arms', fragment([branch, dead, jump, limm(0x40208030, 1), source, alpha]), 1],
    ['dead half', fragment([limm(0x34003800, 1), limm(0x3c003800, 1, 1)], { output: 1 }), 1],
    ['dead non-native', fragment([limm(0x80402860, 2)], { flags: 0x81 }), 1],
    ['dead before read', fragment([dead, source, alpha]), 1],
    ['kill before', fragment([source, kill, alpha], { flags: 0xc9 }), blend(15, 4, 5, 1, 5)],
    ['nonlinear', fragment([nonlinear]), 0],
    ['squared destination factor', fragment([source, sop2 | 2n << 35n]), 0],
    ['dead one arm only', fragment([branch, dead, jump, source, alpha]), 0],
    ['partial half', fragment([dead], { output: 1 }), 0],
    ['predicated dead', fragment([dead | 1n << 41n]), 0],
    ['non-tail', fragment([source, alpha, dead]), 0],
    ['kill after', fragment([source, alpha, kill], { flags: 0xc9 }), 0],
    ['incompatible alpha', fragment([source, sop3 | 1n << 14n]), 0],
    ['dynamic output', fragment([source, add | 1n << 49n | 32n << 7n]), 0],
    ['secondary output', fragment([source, alpha], { secondary: [dead] }), 0],
    ['non-native', fragment([source, alpha], { flags: 0x81 }), 0],
    ['half output', fragment([source, alpha], { output: 1 }), 0],
    ['predicated', fragment([source, alpha | 1n << 57n]), 0],
    ['repeated', fragment([source, alpha | 1n << 44n]), 0],
    ['factored min', fragment([source, alpha | 2n << 18n]), 0],
    ['mask with holes', fragment([source, masked ^ 4n << 43n]), 0],
  ];
}
