#pragma once

#include <cstdint>
#include <cstdio>

// The caller supplies the first 54 bytes and the total file length.
bool supportedBmpHeader(const uint8_t *header, uint32_t fileBytes);

// Stream the dataset's 512x512 BGR24 BMP as 224 RGB888 rows.
class BmpInput {
 public:
  bool open(FILE *file);
  bool readRow(int y, uint8_t *rgb);

 private:
  static constexpr int taps = 5;
  struct Filter {
    int start, count;
    int32_t weights[taps];
  };
  Filter filters_[224];
  uint8_t source_[4][512 * 3];
  uint8_t horizontal_[taps][224 * 3];
  FILE *file_ = nullptr;
  long offset_ = 0;
  bool topDown_ = false;
  int nextRow_ = 0, block_ = -1;
  bool resizeSourceRow(int y);
};
