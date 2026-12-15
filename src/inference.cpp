#include "inference.h"
#include "bmp_input.h"
#include "conv_worker.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <strings.h>
#include <memory>
#include <new>

enum Op { Input, Spatial, Depth, Point, Pool, Shuffle, Average,
          Patch, ChannelNorm, Depth7, GeluPoint, ScaleAdd,
          Depth5, DepthH, DepthV, GeluAct, Clip6, Affine, Avg2, Concat,
          Residual, Multiply, HardGate, SigmoidGate, Position, ClassToken,
          TokenAttn, WindowAttn };
struct Layer {
  Op op;
  int width, channels, a, b, first, stride, relu;
  long offset, weights;
};
#include "layers.h"

namespace {
using File = std::unique_ptr<FILE, decltype(&fclose)>;
using Buffer = std::unique_ptr<float[]>;
Buffer allocate(int count) { return Buffer(new (std::nothrow) float[count]); }
int rowSize(const Layer &l) { return l.width * l.channels; }
// A negative width describes a flat sequence (ViT patches plus class token).
int pixelsOf(const Layer &l) { return l.width < 0 ? -l.width : l.width * l.width; }
bool readFloats(FILE *f, float *p, size_t n) { return fread(p, sizeof(float), n, f) == n; }
bool writeFloats(FILE *f, const float *p, size_t n) { return fwrite(p, sizeof(float), n, f) == n; }

// Give simultaneously live tensors separate files. Each layer then reads
// its inputs and writes its output sequentially, including on FAT cards.
constexpr int layerCount = sizeof(layers) / sizeof(layers[0]);
bool usedLater(int id, int begin);

// Only fuse a complete right branch with no other consumers. Larger filters
// (the 232-channel stage) still use the original bounded, tiled file path.
bool streamableShuffle(int i) {
  if (i + 3 >= layerCount) return false;
  const Layer &p = layers[i], &d = layers[i+1], &q = layers[i+2], &s = layers[i+3];
  if (p.op != Point || d.op != Depth || q.op != Point || s.op != Shuffle ||
      d.a != i || q.a != i+1 || s.b != i+2 || s.a >= i) return false;
  const Layer &src = layers[p.a], &left = layers[s.a];
  const bool split = p.a == s.a;
  const int c = q.channels;
  return p.width == src.width && d.channels == p.channels &&
         q.width == d.width && q.first == 0 && s.width == q.width &&
         s.channels == 2*c && left.width == q.width && left.channels >= c &&
         (split ? d.stride == 1 && p.first == c : d.stride == 2 && p.first == 0) &&
         (src.channels - p.first + 1)*p.channels <= 14*1024 &&
         (d.channels + 1)*c <= 14*1024 &&
         !usedLater(i, i+2) && !usedLater(i+1, i+3) && !usedLater(i+2, i+4);
}

class TensorFiles {
 public:
  // Keep the slot planner and each FAT path buffer out of runPose's frame.
  // Xtensa GCC otherwise reserves space for multiple inlined open() calls
  // even before the first fopen of MODEL.BIN.
  __attribute__((noinline)) explicit TensorFiles(const char *dir) : dir_(dir) {
    int lastUse[layerCount] = {};
    for (int i = 1; i < layerCount; ++i) {
      lastUse[layers[i].a] = i;
      if (layers[i].b) lastUse[layers[i].b] = i;
    }
    lastUse[yawLayer] = lastUse[pitchLayer] = layerCount;
    // A downsampling branch reads its input while writing the shuffle result.
    // Do not let the final file reuse that input slot, even on low-RAM fallback.
    for (int i = 1; i + 3 < layerCount; ++i) {
      if (streamableShuffle(i)) {
        int src = layers[i].a;
        lastUse[src] = std::max(lastUse[src], i+3);
      }
    }
    int availableAfter[layerCount];
    std::fill_n(availableAfter, layerCount, -1);
    for (int i = 0; i < layerCount; ++i) {
      int slot = 0;
      while (availableAfter[slot] >= i) ++slot;
      slots_[i] = slot;
      availableAfter[slot] = lastUse[i];
      slotCount_ = std::max(slotCount_, slot + 1);
    }
  }
  __attribute__((noinline)) File open(int layer, const char *mode) const {
    char path[384];
    makePath(path, sizeof(path), slots_[layer]);
    return File(fopen(path, mode), fclose);
  }
  __attribute__((noinline)) ~TensorFiles() {
    for (int slot = 0; slot < slotCount_; ++slot) {
      char path[384];
      makePath(path, sizeof(path), slot);
      remove(path);
    }
  }
 private:
  void makePath(char *path, size_t n, int slot) const {
    snprintf(path, n, "%s/T%d.BIN", dir_, slot);
  }
  const char *dir_;
  uint8_t slots_[layerCount];
  int slotCount_ = 0;
};

uint32_t updateCrc(uint32_t crc, const uint8_t *chunk, size_t n) {
  static const uint32_t table[] = {
    0, 0x1db71064, 0x3b6e20c8, 0x26d930ac, 0x76dc4190, 0x6b6b51f4, 0x4db26158, 0x5005713c,
    0xedb88320, 0xf00f9344, 0xd6d6a3e8, 0xcb61b38c, 0x9b64c2b0, 0x86d3d2d4, 0xa00ae278, 0xbdbdf21c
  };
  for (size_t i = 0; i < n; ++i) {
    crc ^= chunk[i];
    crc = (crc >> 4) ^ table[crc & 15];
    crc = (crc >> 4) ^ table[crc & 15];
  }
  return crc;
}

// ShuffleNet consumes all parameter ranges in file order on their first use.
// Check those bytes in flight, even when a RAM-limited tile needs a reread.
// Other graphs still validate the entire file before random-access kernels.
class WeightReader {
 public:
  WeightReader(FILE *file, bool sequential) : file_(file), sequential_(sequential) {}
  bool begin(void (*tick)()) {
    if (!file_ || fseek(file_, 0, SEEK_END) || ftell(file_) != long(modelBytes) ||
        fseek(file_, 0, SEEK_SET)) return false;
    if (sequential_) return true;
    std::unique_ptr<uint8_t[]> chunk(new (std::nothrow) uint8_t[4096]);
    if (!chunk) return false;
    size_t n;
    while ((n = fread(chunk.get(), 1, 4096, file_)) > 0) {
      crc_ = updateCrc(crc_, chunk.get(), n);
      checked_ += n;
      tick();
    }
    return valid();
  }
  bool seek(long offset) {
    if (sequential_ && pos_ == offset) return true;
    pos_ = offset;
    return fseek(file_, offset, SEEK_SET) == 0;
  }
  bool read(float *dst, int count) {
    if (!readFloats(file_, dst, count)) return false;
    const long end = pos_ + count * sizeof(float);
    if (sequential_ && end > checked_) {
      if (pos_ > checked_ || end > long(modelBytes)) return false;
      auto bytes = reinterpret_cast<const uint8_t *>(dst);
      crc_ = updateCrc(crc_, bytes + (checked_ - pos_), end - checked_);
      checked_ = end;
    }
    pos_ = end;
    return true;
  }
  bool valid() const {
    return !ferror(file_) && checked_ == long(modelBytes) && ~crc_ == modelCrc;
  }
 private:
  FILE *file_;
  bool sequential_;
  long pos_ = 0, checked_ = 0;
  uint32_t crc_ = ~0U;
};

// Shared dot product for tiled projections and interleaved ShuffleNet rows.
// Keep the original accumulation order for each output channel.
void projectBatch(const float *input, int step, const float *batch, int record,
                  int count, int pixels, int oc, const Layer &out, ConvWorker &worker,
                  float *output, float *pooled, int spacing = 1) {
  const int lanes = record - 1;
  worker.compute(count, pixels * lanes, [&](int first, int end) {
    int j = first;
    // Two independent dot products share each loaded input. Preserve the
    // original accumulation order within each channel, including pooling.
    for (; j + 1 < end; j += 2) {
      const float *a = batch + j * record, *b = a + record;
      for (int p = 0; p < pixels; ++p) {
        const float *pixel = input + p * step;
        float sa = a[0], sb = b[0];
        for (int c = 0; c < lanes; ++c) {
          sa += pixel[c] * a[1 + c];
          sb += pixel[c] * b[1 + c];
        }
        if (out.relu) {
          sa = std::max(sa, 0.f);
          sb = std::max(sb, 0.f);
        }
        if (pooled) {
          pooled[oc + j] += sa;
          pooled[oc + j + 1] += sb;
        } else {
          float *dstPixel = output + (p * out.channels + oc + j) * spacing;
          dstPixel[0] = sa;
          dstPixel[spacing] = sb;
        }
      }
    }
    if (j == end) return;
    const float *weight = batch + j * record;
    for (int p = 0; p < pixels; ++p) {
      const float *pixel = input + p * step;
      float sum = weight[0];
      for (int c = 0; c < lanes; ++c) sum += pixel[c] * weight[1 + c];
      float value = out.relu && sum < 0 ? 0.f : sum;
      if (pooled) pooled[oc + j] += value;
      else output[(p * out.channels + oc + j) * spacing] = value;
    }
  });
}

// Tile by pixels so even ConvNeXt's 3072-channel projections fit in RAM.
bool point(FILE *src, FILE *dst, WeightReader &model, const Layer &out, ConvWorker &worker, void (*tick)(),
           float *pooled = nullptr) {
  const Layer &in = layers[out.a];
  const int total = pixelsOf(out);
  const int lanes = in.channels - out.first, record = lanes + 1;
  // A 7x7 map of 232 active channels fits in a single tile, including
  // output. Avoid loading all projection weights twice on the last stage.
  const int tileLimit = pooled ? (24 * 1024) / lanes
                               : (24 * 1024) / (lanes + out.channels);
  int tile = std::max(1, std::min(total, tileLimit));
  const int block = std::max(1, std::min(out.channels, 6144 / record));
  auto filters = allocate(block * record);
  if (!filters) return false;
  Buffer rows, result, split;
  const int strip = std::min(total, 7);
  if (out.first) split = allocate(strip * in.channels);
  const int step = split ? lanes : in.channels;
  while (tile > 0) {
    rows = allocate(step * tile);
    if (!pooled) result = allocate(out.channels * tile);
    if (rows && (pooled || result)) break;
    rows.reset();
    result.reset();
    tile /= 2;
  }
  if (!tile) return false;
  Buffer cached;
  const int weightCount = record * out.channels;
  if (tile < total && weightCount <= 14 * 1024) cached = allocate(weightCount);
  if (cached && (!model.seek(out.weights) || !model.read(cached.get(), weightCount))) return false;
  for (int base = 0; base < total; base += tile) {
    const int pixels = std::min(tile, total - base);
    if (split) {
      for (int p = 0; p < pixels; p += strip) {
        int n = std::min(strip, pixels - p);
        if (!readFloats(src, split.get(), n * in.channels)) return false;
        for (int t = 0; t < n; ++t)
          std::copy_n(split.get() + t * in.channels + out.first, lanes, rows.get() + (p+t)*lanes);
      }
    } else if (!readFloats(src, rows.get(), pixels * in.channels)) return false;
    if (!cached && !model.seek(out.weights)) return false;
    const int batchSize = cached ? out.channels : block;
    for (int oc = 0; oc < out.channels; oc += batchSize) {
      int count = std::min(batchSize, out.channels - oc);
      const float *batch = cached ? cached.get() + oc * record : filters.get();
      if (!cached && !model.read(filters.get(), count * record)) return false;
      projectBatch(rows.get() + (split ? 0 : out.first), step, batch, record,
                   count, pixels, oc, out, worker, result.get(), pooled);
    }
    if (out.op == GeluPoint) {
      for (int i = 0; i < pixels * out.channels; ++i) {
        float v = result[i];
        result[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
      }
    }
    if (!pooled && !writeFloats(dst, result.get(), pixels * out.channels)) return false;
    tick();
  }
  return true;
}

// All 3x3 operators use a three-row ring. Each source row is read once.
template<class ReadRow, class WriteRow>
bool spatial(ReadRow readRow, WriteRow writeRow, WeightReader &model, const Layer &out,
             ConvWorker &worker, void (*tick)(), bool *noMemory = nullptr) {
  const Layer &in = layers[out.a];
  int lanes = out.op == Spatial ? in.channels : 1;
  int record = 1 + 9 * lanes;
  auto rows = allocate(3 * rowSize(in));
  auto result = allocate(rowSize(out));
  auto weights = allocate(out.channels * record);
  if (!rows || !result || !weights) {
    if (noMemory) *noMemory = true;
    return false;
  }
  if (!model.seek(out.weights) || !model.read(weights.get(), out.channels * record)) return false;
  int next = 0;
  for (int y = 0; y < out.width; ++y) {
    int top = y * out.stride - 1;
    while (next < std::min(in.width, top + 3)) {
      if (!readRow(next, rows.get() + (next % 3) * rowSize(in))) return false;
      ++next;
    }
    auto computeColumns = [&](int first, int end) {
      for (int x = first; x < end; ++x) {
        // Neighbour addresses and boundary checks are shared by all channels.
        const float *pixels[9];
        int offsets[9], taps = 0;
        for (int ky = 0; ky < 3; ++ky) {
          int iy = top + ky;
          if (iy < 0 || iy >= in.width) continue;
          const float *row = rows.get() + (iy % 3) * rowSize(in);
          for (int kx = 0; kx < 3; ++kx) {
            int ix = x * out.stride + kx - 1;
            if (ix < 0 || ix >= in.width) continue;
            pixels[taps] = row + ix * in.channels;
            offsets[taps++] = 1 + (ky * 3 + kx) * lanes;
          }
        }
        float *pixelOut = result.get() + x * out.channels;
        for (int oc = 0; oc < out.channels; ++oc) {
          const float *filter = weights.get() + oc * record;
          float sum = filter[0];
          if (out.op == Depth) {
            for (int t = 0; t < taps; ++t) sum += pixels[t][oc] * filter[offsets[t]];
          } else {
            for (int t = 0; t < taps; ++t)
              for (int c = 0; c < lanes; ++c) sum += pixels[t][c] * filter[offsets[t] + c];
          }
          pixelOut[oc] = out.relu && sum < 0 ? 0.f : sum;
        }
      }
    };
    worker.compute(out.width, out.channels * 9 * lanes, computeColumns);
    if (!writeRow(y, result.get())) return false;
    tick();
  }
  return true;
}

enum class StreamResult { Done, Fallback, Error };

// Stream Point -> Depth -> Point -> Shuffle through the 3-row depth kernel.
// Stride 1 keeps just the two live skip rows. Stride 2 reads a separate left
// branch. Nothing is published when the optional buffers do not fit.
__attribute__((noinline)) StreamResult streamShuffle(
    int i, const TensorFiles &files, WeightReader &model, ConvWorker &worker, void (*tick)()) {
  const Layer &p = layers[i], &d = layers[i+1], &q = layers[i+2], &s = layers[i+3];
  const Layer &src = layers[p.a], &left = layers[s.a];
  const bool split = p.a == s.a;
  const int pr = src.channels - p.first + 1, qr = d.channels + 1;
  const int halfRow = rowSize(q);
  auto pw = allocate(pr * p.channels), qw = allocate(qr * q.channels);
  auto line = allocate(std::max(rowSize(src), rowSize(s)));
  auto skip = allocate(split ? 2 * halfRow : rowSize(left));
  if (!pw || !qw || !line || !skip) return StreamResult::Fallback;
  File input = files.open(p.a, "rb");
  File other = split ? File(nullptr, fclose) : files.open(s.a, "rb");
  File dst = files.open(i+3, "wb");
  if (!input || (!split && !other) || !dst ||
      !model.seek(p.weights) || !model.read(pw.get(), pr*p.channels))
    return StreamResult::Error;
  auto project = [&](int y, float *row) {
    if (!readFloats(input.get(), line.get(), rowSize(src))) return false;
    if (split) {
      float *saved = skip.get() + (y % 2) * halfRow;
      for (int x = 0; x < src.width; ++x)
        std::copy_n(line.get() + x*src.channels, q.channels, saved + x*q.channels);
    }
    projectBatch(line.get() + p.first, src.channels, pw.get(), pr, p.channels,
                 p.width, 0, p, worker, row, nullptr);
    return true;
  };
  auto interleave = [&](int y, const float *row) {
    // Read the second projection after the depth filter for sequential CRC.
    if (y == 0 && (!model.seek(q.weights) || !model.read(qw.get(), qr*q.channels))) return false;
    if (!split && !readFloats(other.get(), skip.get(), rowSize(left))) return false;
    const float *saved = skip.get() + (split ? (y % 2) * halfRow : 0);
    int step = split ? q.channels : left.channels;
    for (int x = 0; x < q.width; ++x)
      for (int j = 0; j < q.channels; ++j)
        line[x*s.channels + 2*j] = saved[x*step + j];
    projectBatch(row, d.channels, qw.get(), qr, q.channels, q.width, 0,
                 q, worker, line.get()+1, nullptr, 2);
    return writeFloats(dst.get(), line.get(), rowSize(s));
  };
  bool noMemory = false;
  if (!spatial(project, interleave, model, d, worker, tick, &noMemory))
    return noMemory ? StreamResult::Fallback : StreamResult::Error;
  return fclose(dst.release()) == 0 ? StreamResult::Done : StreamResult::Error;
}

// Normalized 224x224 RGB input, streamed one row at a time (raw RGB or BMP).
class ImageRows {
 public:
  bool open(const char *path) {
    image_.reset(fopen(path, "rb"));
    if (!image_) return false;
    const char *ext = strrchr(path, '.');
    if (ext && strcasecmp(ext, ".bmp") == 0) {
      bmp_.reset(new (std::nothrow) BmpInput);
      if (!bmp_ || !bmp_->open(image_.get())) return false;
    } else if (fseek(image_.get(), 0, SEEK_END) || ftell(image_.get()) != 224 * 224 * 3 ||
               fseek(image_.get(), 0, SEEK_SET)) return false;
    return true;
  }
  bool readRow(int y, float *row) {
    if (bmp_) {
      if (!bmp_->readRow(y, rgb_)) return false;
    } else if (fread(rgb_, 1, sizeof(rgb_), image_.get()) != sizeof(rgb_)) return false;
    const float mean[] = {0.485f, 0.456f, 0.406f};
    const float stddev[] = {0.229f, 0.224f, 0.225f};
    for (size_t i = 0; i < sizeof(rgb_); ++i)
      row[i] = (rgb_[i] / 255.0f - mean[i % 3]) / stddev[i % 3];
    return true;
  }
 private:
  File image_{nullptr, fclose};
  std::unique_ptr<BmpInput> bmp_;
  uint8_t rgb_[224 * 3];
};

// Pack non-overlapping patches. Swin merging uses [kx, ky, channel].
bool patches(FILE *src, FILE *dst, const char *imagePath, const Layer &out, void (*tick)()) {
  const Layer &in = layers[out.a];
  const int k = out.stride;
  ImageRows image;
  if (!src && !image.open(imagePath)) return false;
  auto row = allocate(rowSize(in)), packed = allocate(rowSize(out));
  if (!row || !packed) return false;
  const int strip = k * in.channels;
  for (int y = 0; y < out.width; ++y) {
    for (int ky = 0; ky < k; ++ky) {
      if (src) {
        if (!readFloats(src, row.get(), rowSize(in))) return false;
      } else if (!image.readRow(y * k + ky, row.get())) return false;
      for (int x = 0; x < out.width; ++x) {
        if (!out.first)
          std::copy_n(row.get() + x * strip, strip, packed.get() + (x * k + ky) * strip);
        else for (int kx = 0; kx < k; ++kx)
          std::copy_n(row.get() + x * strip + kx * in.channels, in.channels,
                      packed.get() + (x * k * k + kx * k + ky) * in.channels);
      }
    }
    if (!writeFloats(dst, packed.get(), rowSize(out))) return false;
    tick();
  }
  return true;
}

// In the widest stage a full 7-row window plus weights exceeds internal RAM.
// Accumulate one kernel row at a time, with weights shared across the row.
bool depth7(FILE *src, FILE *dst, FILE *model, const Layer &out,
            ConvWorker &worker, void (*tick)()) {
  const int c = out.channels, n = rowSize(out);
  auto row = allocate(n), result = allocate(n), kernel = allocate(7 * c), bias = allocate(c);
  if (!row || !result || !kernel || !bias || fseek(model, out.weights, SEEK_SET) ||
      !readFloats(model, bias.get(), c)) return false;
  for (int y = 0; y < out.width; ++y) {
    for (int x = 0; x < out.width; ++x)
      std::copy_n(bias.get(), c, result.get() + x * c);
    int first = std::max(0, y - 3), last = std::min(out.width - 1, y + 3);
    int firstKernel = first - y + 3;
    if (fseek(src, long(first) * n * sizeof(float), SEEK_SET) ||
        fseek(model, out.weights + (1 + 7 * firstKernel) * c * sizeof(float), SEEK_SET))
      return false;
    for (int iy = first; iy <= last; ++iy) {
      if (!readFloats(src, row.get(), n) || !readFloats(model, kernel.get(), 7 * c)) return false;
      worker.compute(out.width, 7 * c, [&](int begin, int end) {
        for (int x = begin; x < end; ++x) {
          float *pixel = result.get() + x * c;
          for (int kx = std::max(0, 3 - x); kx < std::min(7, out.width + 3 - x); ++kx) {
            const float *input = row.get() + (x + kx - 3) * c;
            const float *weight = kernel.get() + kx * c;
            for (int i = 0; i < c; ++i) pixel[i] += input[i] * weight[i];
          }
        }
      });
    }
    if (!writeFloats(dst, result.get(), n)) return false;
    tick();
  }
  return true;
}

bool channelTransform(FILE *src, FILE *skip, FILE *dst, FILE *model, const Layer &out,
                      void (*tick)()) {
  const int c = out.channels, cols = out.width < 0 ? 1 : out.width, n = cols * c;
  auto row = allocate(n), weights = allocate(skip ? c : 2 * c);
  Buffer residual;
  if (skip) residual = allocate(n);
  if (!row || !weights || (skip && !residual) || fseek(model, out.weights, SEEK_SET) ||
      !readFloats(model, weights.get(), skip ? c : 2 * c)) return false;
  for (int y = 0; y < pixelsOf(out) / cols; ++y) {
    if (!readFloats(src, row.get(), n) || (skip && !readFloats(skip, residual.get(), n)))
      return false;
    for (int x = 0; x < cols; ++x) {
      float *v = row.get() + x * c;
      if (skip) {
        for (int i = 0; i < c; ++i) v[i] = residual[x * c + i] + v[i] * weights[i];
        continue;
      }
      float mean = 0, variance = 0;
      for (int i = 0; i < c; ++i) mean += v[i];
      mean /= c;
      for (int i = 0; i < c; ++i) {
        float delta = v[i] - mean;
        variance += delta * delta;
      }
      float inv = 1.0f / sqrtf(variance / c + (out.first ? 1e-5f : 1e-6f));
      for (int i = 0; i < c; ++i)
        v[i] = (v[i] - mean) * inv * weights[i] + weights[c + i];
    }
    if (!writeFloats(dst, row.get(), n)) return false;
    tick();
  }
  return true;
}

// Fixed ShuffleNet stem: decode/normalize -> convolution/ReLU -> max pool.
// Only the pooled rows reach the TF card. Odd convolution rows contribute to
// both neighbouring pool windows, so keep their horizontal maxima for reuse.
bool imageStem(FILE *dst, const char *path, WeightReader &model, ConvWorker &worker, void (*tick)()) {
  const Layer &conv = layers[1], &pool = layers[2];
  ImageRows image;
  if (!image.open(path)) return false;
  auto readRow = [&](int y, float *row) { return image.readRow(y, row); };
  auto maxima = allocate(rowSize(pool)), completed = allocate(rowSize(pool));
  if (!maxima || !completed) return false;
  std::fill_n(maxima.get(), rowSize(pool), 0.f);
  auto poolRow = [&](int y, const float *row) {
    for (int x = 0; x < pool.width; ++x) {
      int mid = 2 * x;
      for (int c = 0; c < pool.channels; ++c) {
        int i = x * pool.channels + c;
        float h = row[mid * pool.channels + c];
        if (mid > 0) h = std::max(h, row[(mid - 1) * pool.channels + c]);
        if (mid + 1 < conv.width) h = std::max(h, row[(mid + 1) * pool.channels + c]);
        completed[i] = std::max(maxima[i], h);
        maxima[i] = (y % 2 == 1) ? h : completed[i];
      }
    }
    return (y % 2 == 0 && y + 1 < conv.width) || writeFloats(dst, completed.get(), rowSize(pool));
  };
  return spatial(readRow, poolRow, model, conv, worker, tick);
}

// Image -> first 3x3 convolution without a following max pool (e.g. RepVGG stem).
bool imageSpatial(FILE *dst, const char *path, WeightReader &model, const Layer &out,
                  ConvWorker &worker, void (*tick)()) {
  ImageRows image;
  if (!image.open(path)) return false;
  auto readRow = [&](int y, float *row) { return image.readRow(y, row); };
  auto writeRow = [&](int, const float *row) {
    return writeFloats(dst, row, rowSize(out));
  };
  return spatial(readRow, writeRow, model, out, worker, tick);
}

// Global average of a width x width feature map (channels-last in the file).
bool average(FILE *src, FILE *dst, const Layer &out, void (*tick)()) {
  const Layer &in = layers[out.a];
  if (out.width != 1 || in.channels != out.channels) return false;
  auto sums = allocate(out.channels), row = allocate(rowSize(in));
  if (!sums || !row) return false;
  std::fill_n(sums.get(), out.channels, 0.f);
  for (int y = 0; y < in.width; ++y) {
    if (!readFloats(src, row.get(), rowSize(in))) return false;
    for (int x = 0; x < in.width; ++x)
      for (int c = 0; c < out.channels; ++c) sums[c] += row[x * in.channels + c];
    tick();
  }
  const float scale = 1.0f / float(in.width * in.width);
  for (int c = 0; c < out.channels; ++c) sums[c] *= scale;
  return writeFloats(dst, sums.get(), out.channels);
}

// General 3x3 convolution over a tensor file. Unlike the original kernel this
// streams weights per output-channel block and processes output rows in tiles,
// trading extra SD reads for a bounded RAM footprint (for RepVGG's large 3x3s).
bool spatialTiled(FILE *src, FILE *dst, FILE *model, const Layer &out,
                  ConvWorker &worker, void (*tick)()) {
  const Layer &in = layers[out.a];
  const int inW = in.width, inC = in.channels;
  const int outW = out.width, outC = out.channels;
  const int stride = out.stride;
  const int inRow = inW * inC, outRowAll = outW * outC;
  const int record = 1 + 9 * inC;
  const int budget = 28672;  // floats, ~112 KB including input rows and weights
  int th = std::max(1, std::min(outW, (budget - record) / outRowAll));
  while (th > 1) {
    int sr = std::min(inW, (th - 1) * stride + 3);
    if (th * outRowAll + sr * inRow + record <= budget) break;
    --th;
  }
  const int srcRows = std::min(inW, (th - 1) * stride + 3);
  const int weightBlock = std::max(1, std::min(
      outC, (budget - th * outRowAll - srcRows * inRow) / record));
  auto weights = allocate(weightBlock * record);
  auto rows = allocate(srcRows * inRow);
  auto result = allocate(th * outRowAll);
  if (!weights || !rows || !result) return false;
  for (int y0 = 0; y0 < outW; y0 += th) {
    const int height = std::min(th, outW - y0);
    const int first = std::max(0, y0 * stride - 1);
    const int last = std::min(inW - 1, (y0 + height - 1) * stride + 1);
    const int count = last - first + 1;
    if (fseek(src, long(first) * inRow * sizeof(float), SEEK_SET) ||
        !readFloats(src, rows.get(), size_t(count) * inRow)) return false;
    for (int oc0 = 0; oc0 < outC; oc0 += weightBlock) {
      const int block = std::min(weightBlock, outC - oc0);
      if (fseek(model, out.weights + long(oc0) * record * sizeof(float), SEEK_SET) ||
          !readFloats(model, weights.get(), block * record)) return false;
      for (int yy = 0; yy < height; ++yy) {
        const int y = y0 + yy;
        const int top = y * stride - 1;
        worker.compute(outW, block * 9 * inC, [&](int xFirst, int xEnd) {
          for (int x = xFirst; x < xEnd; ++x) {
            const float *pixels[9];
            int offsets[9], taps = 0;
            for (int ky = 0; ky < 3; ++ky) {
              const int iy = top + ky;
              if (iy < 0 || iy >= inW) continue;
              const float *prow = rows.get() + (iy - first) * inRow;
              for (int kx = 0; kx < 3; ++kx) {
                const int ix = x * stride + kx - 1;
                if (ix < 0 || ix >= inW) continue;
                pixels[taps] = prow + ix * inC;
                offsets[taps++] = 1 + (ky * 3 + kx) * inC;
              }
            }
            float *outPixel = result.get() + yy * outRowAll + x * outC + oc0;
            for (int j = 0; j < block; ++j) {
              const float *filter = weights.get() + j * record;
              float sum = filter[0];
              for (int t = 0; t < taps; ++t)
                for (int c = 0; c < inC; ++c)
                  sum += pixels[t][c] * filter[offsets[t] + c];
              outPixel[j] = out.relu && sum < 0 ? 0.f : sum;
            }
          }
        });
      }
      tick();
    }
    for (int yy = 0; yy < height; ++yy) {
      if (!writeFloats(dst, result.get() + yy * outRowAll, outRowAll)) return false;
    }
  }
  return true;
}

bool shuffle(FILE *src, FILE *second, FILE *dst, const Layer &out) {
  const Layer &left = layers[out.a], &right = layers[out.b];
  auto a = allocate(rowSize(left)), b = allocate(rowSize(right)), row = allocate(rowSize(out));
  if (!a || !b || !row) return false;
  for (int y = 0; y < out.width; ++y) {
    if (!readFloats(src, a.get(), rowSize(left)) || !readFloats(second, b.get(), rowSize(right)))
      return false;
    for (int x = 0; x < out.width; ++x)
      for (int c = 0; c < right.channels; ++c) {
        int i = x * out.channels + 2 * c;
        row[i] = a[x * left.channels + c];
        row[i + 1] = b[x * right.channels + c];
      }
    if (!writeFloats(dst, row.get(), rowSize(out))) return false;
  }
  return true;
}

#include "extra_ops.h"

int bestAngle(const TensorFiles &files, int id) {
  File f = files.open(id, "rb");
  int n = layers[id].channels;
  auto scores = allocate(n);
  if (!f || !scores || !readFloats(f.get(), scores.get(), n)) return -1;
  return int(std::max_element(scores.get(), scores.get() + n) - scores.get());
}
}  // namespace

bool runPose(const char *modelPath, const char *imagePath, const char *scratchDir,
             int &yaw, int &pitch, void (*report)(int, int), void (*tick)(), ConvTiming *timing) {
  File model(fopen(modelPath, "rb"), fclose);
  const bool legacyStem = layerCount > 2 && layers[1].op == Spatial &&
                          layers[2].op == Pool && layers[2].a == 1;
  WeightReader weights(model.get(), legacyStem);
  if (!weights.begin(tick)) return false;
  TensorFiles files(scratchDir);
  ConvWorker worker;
  report(1, layerCount - 1);
  int start = 1;
  if (legacyStem) {
    File stem = files.open(2, "wb");
    if (!stem || !imageStem(stem.get(), imagePath, weights, worker, tick) ||
        fclose(stem.release()) != 0) return false;
    start = 3;
  }
  for (int i = start; i < layerCount; ++i) {
    report(i, layerCount - 1);
    const Layer &out = layers[i];
    if (streamableShuffle(i)) {
      auto result = streamShuffle(i, files, weights, worker, tick);
      if (result == StreamResult::Error) return false;
      if (result == StreamResult::Done) {
        if (timing) ++timing->streamedBlocks;
        i += 3;
        report(i, layerCount - 1);
        continue;
      }
    }
    if (out.op == Spatial && out.a == 0) {
      File dst = files.open(i, "wb");
      if (!dst) return false;
      bool ok = imageSpatial(dst.get(), imagePath, weights, out, worker, tick);
      if (!ok || fclose(dst.release()) != 0) return false;
      tick();
      continue;
    }
    if (out.op == Patch) {
      File input = out.a == 0 ? File(nullptr, fclose) : files.open(out.a, "rb");
      File dst = files.open(i, "wb");
      if ((out.a != 0 && !input) || !dst ||
          !patches(input.get(), dst.get(), imagePath, out, tick) ||
          fclose(dst.release()) != 0) return false;
      continue;
    }
    File src = files.open(out.a, "rb");
    if (!src) return false;
    // SE also pools a Point output but needs its full map again for gating.
    if (out.op == Point && i + 1 < layerCount && layers[i + 1].op == Average &&
        !usedLater(i, i + 2) &&
        layers[i + 1].a == i) {
      auto sums = allocate(out.channels);
      if (!sums) return false;
      std::fill_n(sums.get(), out.channels, 0.f);
      if (!point(src.get(), nullptr, weights, out, worker, tick, sums.get())) return false;
      src.reset();  // The pooled output may reuse this input's file slot.
      for (int c = 0; c < out.channels; ++c) sums[c] /= out.width * out.width;
      File dst = files.open(++i, "wb");
      if (!dst || !writeFloats(dst.get(), sums.get(), out.channels) ||
          fclose(dst.release()) != 0) return false;
      continue;
    }
    File dst = files.open(i, "wb");
    if (!dst) return false;
    bool ok;
    if (out.op == Point || out.op == GeluPoint) {
      ok = point(src.get(), dst.get(), weights, out, worker, tick);
    } else if (out.op == Depth7) {
      ok = depth7(src.get(), dst.get(), model.get(), out, worker, tick);
    } else if (out.op == ChannelNorm || out.op == ScaleAdd) {
      File skip = out.op == ScaleAdd ? files.open(out.b, "rb") : File(nullptr, fclose);
      ok = (out.op != ScaleAdd || skip) &&
           channelTransform(src.get(), skip.get(), dst.get(), model.get(), out, tick);
    } else if (out.op == Shuffle) {
      File second = files.open(out.b, "rb");
      ok = second && shuffle(src.get(), second.get(), dst.get(), out);
    } else if (out.op == Depth) {
      auto readRow = [&](int, float *row) { return readFloats(src.get(), row, rowSize(layers[out.a])); };
      auto writeRow = [&](int, const float *row) { return writeFloats(dst.get(), row, rowSize(out)); };
      ok = spatial(readRow, writeRow, weights, out, worker, tick);
    } else if (out.op == Spatial) {
      ok = spatialTiled(src.get(), dst.get(), model.get(), out, worker, tick);
    } else if (out.op == Average) {
      ok = average(src.get(), dst.get(), out, tick);
    } else {
      File other = out.b ? files.open(out.b, "rb") : File(nullptr, fclose);
      ok = (!out.b || other) &&
           extraOp(src.get(), other.get(), dst.get(), model.get(), out, tick);
    }
    if (!ok || fclose(dst.release()) != 0) return false;
    tick();
  }
  if (!weights.valid()) return false;
  yaw = bestAngle(files, yawLayer);
  pitch = bestAngle(files, pitchLayer);
  if (timing) {
    timing->mathMs = worker.mathUs / 1000;
    timing->parallelTiles = worker.parallelTiles;
  }
  return yaw >= 0 && pitch >= 0;
}
