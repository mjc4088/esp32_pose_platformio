// Included inside inference.cpp's private namespace after the layer table.
// All tensor streams are float32, channels last. Offsets in layers.h are bytes.
bool usedLater(int id, int begin) {
  for (int i = begin; i < layerCount; ++i)
    if (layers[i].a == id || layers[i].b == id) return true;
  return false;
}

bool ghostDepth(FILE *src, FILE *dst, FILE *model, const Layer &out, void (*tick)()) {
  const Layer &in = layers[out.a];
  const int h = out.op == DepthH ? 1 : 5, w = out.op == DepthV ? 1 : 5;
  const int c = out.channels, n = rowSize(in), record = h * w + 1;
  auto rows = allocate(h * n), result = allocate(rowSize(out)), filters = allocate(record * c);
  if (!rows || !result || !filters || fseek(model, out.weights, SEEK_SET) ||
      !readFloats(model, filters.get(), record * c)) return false;
  int next = 0;
  for (int y = 0; y < out.width; ++y) {
    const int top = y * out.stride - h / 2;
    while (next < std::min(in.width, top + h)) {
      if (!readFloats(src, rows.get() + (next % h) * n, n)) return false;
      ++next;
    }
    for (int x = 0; x < out.width; ++x) {
      const int left = x * out.stride - w / 2;
      for (int i = 0; i < c; ++i) {
        const float *f = filters.get() + i * record;
        float sum = f[0];
        for (int ky = 0; ky < h; ++ky) {
          const int iy = top + ky;
          if (iy < 0 || iy >= in.width) continue;
          const float *r = rows.get() + (iy % h) * n;
          for (int kx = 0; kx < w; ++kx) {
            const int ix = left + kx;
            if (ix >= 0 && ix < in.width) sum += r[ix*c+i] * f[1 + ky*w + kx];
          }
        }
        result[x*c+i] = sum;
      }
    }
    if (!writeFloats(dst, result.get(), rowSize(out))) return false;
    tick();
  }
  return true;
}

bool poolPairs(FILE *src, FILE *dst, const Layer &out, void (*tick)()) {
  const int n = rowSize(layers[out.a]), c = out.channels;
  auto pair = allocate(2*n);
  if (!pair) return false;
  for (int y = 0; y < out.width; ++y) {
    if (!readFloats(src, pair.get(), 2*n)) return false;
    for (int x = 0; x < out.width; ++x)
      for (int i = 0; i < c; ++i) {
        int j = 2*x*c+i;
        pair[x*c+i] = (pair[j] + pair[j+c] + pair[n+j] + pair[n+j+c]) * 0.25f;
      }
    if (!writeFloats(dst, pair.get(), rowSize(out))) return false;
    tick();
  }
  return true;
}

// QKV files store [token][Q,K,V][head][channel]. Process one head and
// one window at a time. ViT needs two 197 x 64 buffers, no full score matrix.
bool attention(FILE *src, FILE *dst, FILE *model, const Layer &out, void (*tick)()) {
  const bool swin = out.op == WindowAttn;
  const int width = out.width, shift = swin ? out.stride : 0;
  const int c = out.channels, heads = out.first, dim = c / heads;
  const int n = swin ? 49 : -width, windows = pixelsOf(out) / n;
  auto keys = allocate(n*dim), values = allocate(n*dim), query = allocate(dim);
  auto result = allocate(dim), scores = allocate(n), bias = allocate(swin ? n*n : 1);
  if (!keys || !values || !query || !result || !scores || !bias) return false;
  // Reserve the file sequentially before scattering the shifted window outputs.
  std::fill_n(keys.get(), n*dim, 0.f);
  for (int i = 0; i < windows * heads; ++i)
    if (!writeFloats(dst, keys.get(), n*dim)) return false;
  const float scale = 1.f / sqrtf(float(dim));
  for (int h = 0; h < heads; ++h) {
    if (swin && (fseek(model, out.weights + long(h)*n*n*sizeof(float), SEEK_SET) ||
                 !readFloats(model, bias.get(), n*n))) return false;
    for (int window = 0; window < windows; ++window) {
      const int y0 = swin ? (window / (width/7))*7 + shift : 0;
      const int x0 = swin ? (window % (width/7))*7 + shift : 0;
      auto index = [&](int t) {
        if (!swin) return t;
        return ((y0 + t/7) % width)*width + (x0 + t%7) % width;
      };
      auto region = [&](int t) {
        return 2 * (y0 + t/7 >= width) + (x0 + t%7 >= width);
      };
      auto readVector = [&](int t, int field, float *p) {
        long pos = (long(index(t))*3 + field)*c + h*dim;
        return !fseek(src, pos*sizeof(float), SEEK_SET) && readFloats(src, p, dim);
      };
      for (int j = 0; j < n; ++j) {
        if (!readVector(j, 1, keys.get() + j*dim) ||
            !readVector(j, 2, values.get() + j*dim)) return false;
        if (j % 8 == 0) tick();
      }
      for (int i = 0; i < n; ++i) {
        if (!readVector(i, 0, query.get())) return false;
        float peak = -INFINITY;
        for (int j = 0; j < n; ++j) {
          float dot = 0;
          for (int k = 0; k < dim; ++k) dot += query[k] * keys[j*dim+k];
          float score = dot * scale;
          if (swin) {
            score += bias[i*n+j];
            if (shift && region(i) != region(j)) score -= 100.f;
          }
          scores[j] = score;
          peak = std::max(peak, score);
        }
        float sum = 0;
        std::fill_n(result.get(), dim, 0.f);
        for (int j = 0; j < n; ++j) {
          float prob = expf(scores[j] - peak);
          sum += prob;
          for (int k = 0; k < dim; ++k) result[k] += prob * values[j*dim+k];
        }
        for (int k = 0; k < dim; ++k) result[k] /= sum;
        long offset = long(index(i))*c + h*dim;
        if (fseek(dst, offset*sizeof(float), SEEK_SET) || !writeFloats(dst, result.get(), dim))
          return false;
        tick();
      }
    }
  }
  return true;
}

bool extraOp(FILE *src, FILE *other, FILE *dst, FILE *model, const Layer &out, void (*tick)()) {
  switch (out.op) {
    case WindowAttn: case TokenAttn: return attention(src, dst, model, out, tick);
    case Depth5: case DepthH: case DepthV: return ghostDepth(src, dst, model, out, tick);
    case Avg2: return poolPairs(src, dst, out, tick);
    default: break;
  }
  const Layer &in = layers[out.a], &rhs = layers[out.b];
  const int c = out.channels;
  const bool gate = out.op == HardGate || out.op == SigmoidGate;
  auto a = allocate(c), b = allocate(gate ? rowSize(rhs) : 2*c);
  if (!a || !b) return false;
  if (out.op == Position || out.op == Affine) {
    if (fseek(model, out.weights, SEEK_SET)) return false;
    if (out.op == Affine && !readFloats(model, b.get(), 2*c)) return false;
  }
  int last = -1;
  for (int p = 0; p < pixelsOf(out); ++p) {
    if (out.op == Position && p == 0) std::fill_n(a.get(), c, 0.f);
    else if (!readFloats(src, a.get(), in.channels)) return false;
    if (gate) {
      // Nearest-neighbour expansion, including a 3x3 gate over a 7x7 map.
      const int y = (p / out.width) * rhs.width / out.width;
      if (y != last && !readFloats(other, b.get(), rowSize(rhs))) return false;
      last = y;
    } else if (other && !readFloats(other, b.get(), rhs.channels)) return false;
    if (out.op == Position && !readFloats(model, b.get(), c)) return false;
    const int start = gate ? ((p % out.width) * rhs.width / out.width) * c : 0;
    for (int i = 0; i < c; ++i) {
      float &v = a[i];
      switch (out.op) {
        case ClassToken: break;
        case Concat: if (i >= in.channels) v = b[i-in.channels]; break;
        case Residual: case Position: v += b[i]; break;
        case Multiply: v *= b[i]; break;
        case HardGate: v *= std::min(1.f, std::max(0.f, (b[start+i]+3.f)/6.f)); break;
        case SigmoidGate: v /= 1.f + expf(-b[start+i]); break;
        case Clip6: v = std::min(6.f, std::max(0.f, v)); break;
        case GeluAct: v *= 0.5f * (1.f + erff(v * 0.7071067811865475f)); break;
        case Affine: v = v * b[i] + b[c+i]; break;
        default: return false;
      }
    }
    if (!writeFloats(dst, a.get(), c)) return false;
    if (p % 32 == 0) tick();
  }
  return true;
}
