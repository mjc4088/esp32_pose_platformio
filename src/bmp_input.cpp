#include "bmp_input.h"
#include <algorithm>
#include <cstdlib>

namespace {
uint32_t le32(const uint8_t *p) {
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
         (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
constexpr int unit = 1 << 22;  // Pillow's RGB8 resampler precision
uint8_t roundPixel(int32_t sum) { return (sum + unit / 2) / unit; }
}

bool supportedBmpHeader(const uint8_t *h, uint32_t fileBytes) {
  const uint32_t offset = le32(h + 10), dib = le32(h + 14), height = le32(h + 22);
  if (h[0] != 'B' || h[1] != 'M' || dib < 40 || offset < 14 || dib > offset - 14 ||
      le32(h + 18) != 512 || (height != 512 && height != uint32_t(-512)) ||
      h[26] != 1 || h[27] || h[28] != 24 || h[29] || le32(h + 30) != 0) return false;
  constexpr uint32_t pixels = 512 * 512 * 3;
  return fileBytes >= pixels && offset <= fileBytes - pixels;
}

bool BmpInput::open(FILE *file) {
  uint8_t h[54];
  if (fread(h, 1, sizeof(h), file) != sizeof(h) || fseek(file, 0, SEEK_END)) return false;
  const long bytes = ftell(file);
  if (bytes < 0 || !supportedBmpHeader(h, static_cast<uint32_t>(bytes))) return false;
  file_ = file;
  offset_ = static_cast<long>(le32(h + 10));
  topDown_ = le32(h + 22) != 512;
  nextRow_ = 0;
  block_ = -1;

  // For a 16/7 reduction, in units of 1/14 source pixel the output
  // centre is 32*x+16, source centre 14*i+7 and triangle radius 32.
  for (int x = 0; x < 224; ++x) {
    Filter &f = filters_[x];
    int center = 32 * x + 16, total = 0;
    f.count = 0;
    for (int i = std::max(0, (center - 39) / 14); i <= std::min(511, (center + 25) / 14); ++i) {
      int weight = 32 - std::abs(14 * i + 7 - center);
      if (weight <= 0) continue;
      if (!f.count) f.start = i;
      f.weights[f.count++] = weight;
      total += weight;
    }
    for (int k = 0; k < f.count; ++k)
      f.weights[k] = (f.weights[k] * unit + total / 2) / total;
  }
  return true;
}

bool BmpInput::resizeSourceRow(int y) {
  int physical = topDown_ ? y : 511 - y;
  int block = physical / 4;
  if (block_ != block) {
    if (fseek(file_, offset_ + block * long(sizeof(source_)), SEEK_SET) ||
        fread(source_, 1, sizeof(source_), file_) != sizeof(source_)) return false;
    block_ = block;
  }
  const uint8_t *input = source_[physical % 4];
  uint8_t *output = horizontal_[y % taps];
  for (int x = 0; x < 224; ++x) {
    const Filter &f = filters_[x];
    for (int c = 0; c < 3; ++c) {
      int32_t sum = 0;
      for (int k = 0; k < f.count; ++k)
        sum += f.weights[k] * input[3 * (f.start + k) + 2 - c];
      output[3 * x + c] = roundPixel(sum);
    }
  }
  return true;
}

bool BmpInput::readRow(int y, uint8_t *rgb) {
  const Filter &f = filters_[y];
  while (nextRow_ < f.start + f.count) {
    if (!resizeSourceRow(nextRow_)) return false;
    ++nextRow_;
  }
  for (int i = 0; i < 224 * 3; ++i) {
    int32_t sum = 0;
    for (int k = 0; k < f.count; ++k)
      sum += f.weights[k] * horizontal_[(f.start + k) % taps][i];
    rgb[i] = roundPixel(sum);
  }
  return true;
}
