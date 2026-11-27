import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { crc32, deflateRawSync, deflateSync, inflateSync } from 'node:zlib';

// The contest supplies non-interlaced, unfiltered RGBA8 with one zlib stream.
function readScreen(file) {
  const header = file.subarray(16, 29);
  const width = header.readUInt32BE(0);
  const height = header.readUInt32BE(4);
  if (!header.subarray(8).equals(Buffer.from([8, 6, 0, 0, 0]))) throw Error('Unexpected input format');
  const blocks = [];
  for (let start = 8; start < file.length;) {
    const length = file.readUInt32BE(start);
    if (file.toString('ascii', start + 4, start + 8) === 'IDAT') {
      blocks.push(file.subarray(start + 8, start + 8 + length));
    }
    start += length + 12;
  }
  const raw = inflateSync(Buffer.concat(blocks));
  const stride = width * 4;
  if (raw.length !== height * (1 + stride)) throw Error('Unexpected input dimensions');
  const rgba = Buffer.allocUnsafe(height * stride);
  for (let y = 0; y < height; y++) {
    const offset = y * (1 + stride);
    if (raw[offset] !== 0) throw Error('Unexpected input filter');
    raw.copy(rgba, y * stride, offset + 1, offset + 1 + stride);
  }
  return { rgba, width, height };
}

function chunk(name, data) {
  const result = Buffer.allocUnsafe(data.length + 12);
  result.writeUInt32BE(data.length, 0);
  result.write(name, 4, 'ascii');
  data.copy(result, 8);
  result.writeUInt32BE(crc32(result.subarray(4, data.length + 8)), data.length + 8);
  return result;
}

function imageFile(width, height, type, extra, stream) {
  const header = Buffer.alloc(13);
  header.writeUInt32BE(width);
  header.writeUInt32BE(height, 4);
  header[8] = 8;
  header[9] = type;
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', header),
    ...extra, chunk('IDAT', stream), chunk('IEND', Buffer.alloc(0))]);
}

function paletteModel(order, rgba) {
  const lookup = new Map(order.map((key, index) => [key, index]));
  const table = Buffer.alloc(order.length * 3);
  const alpha = Buffer.alloc(order.length);
  let alphaLength = 0;
  for (let i = 0; i < order.length; i++) {
    const key = order[i];
    table[i * 3] = key >>> 24;
    table[i * 3 + 1] = key >>> 16;
    table[i * 3 + 2] = key >>> 8;
    alpha[i] = key & 255;
    if (alpha[i] !== 255) alphaLength = i + 1;
  }
  const samples = Buffer.allocUnsafe(rgba.length / 4);
  for (let i = 0; i < samples.length; i++) samples[i] = lookup.get(rgba.readUInt32BE(i * 4));
  const extra = [chunk('PLTE', table)];
  if (alphaLength) extra.push(chunk('tRNS', alpha.subarray(0, alphaLength)));
  return { type: 3, channels: 1, samples, extra };
}

function* models(rgba) {
  let opaque = true, gray = true;
  let colors = new Map();
  for (let p = 0; p < rgba.length; p += 4) {
    if (rgba[p + 3] !== 255) opaque = false;
    if (rgba[p] !== rgba[p + 1] || rgba[p] !== rgba[p + 2]) gray = false;
    if (colors) {
      const key = rgba.readUInt32BE(p);
      colors.set(key, (colors.get(key) || 0) + 1);
      if (colors.size > 256) colors = null;
    }
  }
  if (colors) {
    const sequence = Array.from(colors.keys());
    yield paletteModel(sequence, rgba);
    yield paletteModel(sequence.sort((a, b) => colors.get(b) - colors.get(a) || a - b), rgba);
  }
  const type = gray ? (opaque ? 0 : 4) : (opaque ? 2 : 6);
  const channels = ({0: 1, 2: 3, 4: 2, 6: 4})[type];
  if (colors && !gray) return;
  if (type === 6) { yield { type, channels, samples: rgba, extra: [] }; return; }
  const samples = Buffer.allocUnsafe(rgba.length / 4 * channels);
  for (let p = 0, j = 0; p < rgba.length; p += 4) {
    samples[j++] = rgba[p];
    if (!gray) { samples[j++] = rgba[p + 1]; samples[j++] = rgba[p + 2]; }
    if (!opaque) samples[j++] = rgba[p + 3];
  }
  yield { type, channels, samples, extra: [] };
}

function residualCost(byte) { return byte < 128 ? byte : 256 - byte; }

// Score filters by circular residual and by runs of identical residuals. A large
// flat area with a handful of seams benefits from the latter with indexed data.
function variants(samples, stride, channels, height) {
  const count = (stride + 1) * height;
  const candidates = Array.from({length: 6}, () => Buffer.allocUnsafe(count));
  const rows = Array.from({length: 5}, () => Buffer.allocUnsafe(stride));
  for (let y = 0; y < height; y++) {
    const costs = [0, 0, 0, 0, 0], runs = [0, 0, 0, 0, 0];
    const offset = y * stride;
    for (let x = 0; x < stride; x++) {
      const i = offset + x, value = samples[i];
      const left = x >= channels ? samples[i - channels] : 0;
      const up = y > 0 ? samples[i - stride] : 0;
      const corner = y > 0 && x >= channels ? samples[i - stride - channels] : 0;
      const dl = Math.abs(up - corner), du = Math.abs(left - corner), dc = Math.abs(left + up - 2 * corner);
      const predictor = dl <= du && dl <= dc ? left : du <= dc ? up : corner;
      rows[0][x] = value;
      rows[1][x] = value - left;
      rows[2][x] = value - up;
      rows[3][x] = value - ((left + up) >> 1);
      rows[4][x] = value - predictor;
      for (let k = 0; k < 5; k++) {
        const v = rows[k][x];
        costs[k] += residualCost(v);
        if (x === 0 || v !== rows[k][x-1]) runs[k]++;
      }
    }
    let magnitude = 0, runAware = 0;
    for (let k = 1; k < 5; k++) {
      if (costs[k] < costs[magnitude]) magnitude = k;
      if (costs[k] + 24 * runs[k] < costs[runAware] + 24 * runs[runAware]) runAware = k;
    }
    const dest = y * (1 + stride);
    for (const [n, k] of [0, 1, 2, 4, magnitude, runAware].entries()) {
      candidates[n][dest] = k;
      rows[k].copy(candidates[n], dest + 1);
    }
  }
  return candidates;
}

// A desktop title bar, a photograph, and plain text have very different
// repetition patterns. Pick a filter schedule per band using a real deflate
// estimate with the chosen preceding lines as a dictionary. The final image
// still uses a single uninterrupted stream.
function bandSchedule(filtered, stride, height, rowsPerBand) {
  const result = Buffer.allocUnsafe(filtered[0].length);
  for (let row = 0; row < height; row += rowsPerBand) {
    const start = row * stride, end = Math.min(height, row + rowsPerBand) * stride;
    const dictionary = result.subarray(Math.max(0, start - 32768), start);
    let bestBytes = Infinity, best = 0;
    for (let i = 0; i < filtered.length; i++) {
      const block = filtered[i].subarray(start, end);
      const trial = deflateRawSync(block, {level: 4, dictionary});
      if (trial.length < bestBytes) { best = i; bestBytes = trial.length; }
    }
    filtered[best].copy(result, start, start, end);
  }
  return result;
}

function repack(file) {
  const { rgba, width, height } = readScreen(file);
  let best, winner;
  for (const {type, channels, samples, extra} of models(rgba)) {
    const filtered = variants(samples, channels * width, channels, height);
    for (const candidate of filtered) {
      const stream = deflateSync(candidate, {level: 9});
      const encoded = imageFile(width, height, type, extra, stream);
      if (!best || encoded.length < best.length) {
        best = encoded;
        winner = { filtered, type, channels, extra, candidate };
      }
    }
  }
  const stride = width * winner.channels + 1;
  const schedules = [winner.candidate, bandSchedule(winner.filtered, stride, height, 16)];
  for (const raw of schedules) {
    for (const strategy of [0, 1]) {
      const stream = deflateSync(raw, {level: 9, memLevel: 9, strategy});
      const encoded = imageFile(width, height, winner.type, winner.extra, stream);
      if (encoded.length < best.length) best = encoded;
    }
  }
  return best;
}

const input = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const output = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(input).sort()) {
  const answer = repack(readFileSync(join(input, id, 'image.png')));
  mkdirSync(join(output, id), {recursive: true});
  writeFileSync(join(output, id, 'image.png'), answer);
}
