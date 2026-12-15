#include <Arduino.h>
#include <SD.h>
#include <SPI.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#include "bmp_input.h"
#include "inference.h"

// The loop task also runs FatFS, stdio and the inference kernels.
SET_LOOP_TASK_STACK_SIZE(16 * 1024);

constexpr int kCs = 5;
#ifndef POSE_SERIAL_BAUD
#define POSE_SERIAL_BAUD 115200
#endif
#ifndef POSE_SD_HZ
#define POSE_SD_HZ 4000000
#endif
bool ready = false;
std::atomic<unsigned> uartErrors{0};

void reportLayer(int done, int total) {
  if (done == 1 || done % 5 == 0 || done == total)
    Serial.printf("Layer %d/%d\n", done, total);
}

void yieldRow() {
  static uint32_t last = 0;
  uint32_t now = millis();
  if (now - last >= 40) {
    delay(1);
    last = now;
  }
}

void recognize(const char *filename) {
  // A failed CMD13 can leave the SD driver uninitialized after a long idle.
  // Recover before reserving any scratch files, while no handles are open.
  if (!SD.exists("/MODEL.BIN")) {
    Serial.println("Cannot access MODEL.BIN. Retrying TF mount at 4 MHz.");
    SD.end();
    ready = SD.begin(kCs, SPI, 4000000, "/sd");
    if (!ready || !SD.exists("/MODEL.BIN")) {
      Serial.println("TF card unavailable or MODEL.BIN missing. Check card and press EN.");
      return;
    }
  }
  String image = String("/sd/") + filename;
  // Reserve an empty directory for this inference's sequential tensor streams.
  char scratch[32];
  for (int i = 0; i <= 99; ++i) {
    snprintf(scratch, sizeof(scratch), "/sd/POSE%02d.TMP", i);
    if (!SD.exists(scratch + 3)) break;
    if (i == 99) {
      Serial.println("No unused POSEnn.TMP filename");
      return;
    }
  }
  if (!SD.mkdir(scratch + 3)) {
    Serial.println("Could not create scratch directory on TF card.");
    return;
  }
  int yaw, pitch;
  ConvTiming timing;
  Serial.printf("Reading %s and checking MODEL.BIN ...\n", filename);
  uint32_t start = millis();
  bool ok = runPose("/sd/MODEL.BIN", image.c_str(), scratch, yaw, pitch,
                    reportLayer, yieldRow, &timing);
  Serial.printf("loopTask minimum free stack: %u bytes\n",
                (unsigned)uxTaskGetStackHighWaterMark(nullptr));
  if (!SD.rmdir(scratch + 3)) Serial.println("Could not remove temporary directory.");
  if (ok) Serial.printf("%s yaw=%d pitch=%d elapsed_ms=%lu conv_math_ms=%u dual_tiles=%u streamed_blocks=%u\n",
                        filename, yaw, pitch, (unsigned long)(millis() - start),
                        timing.mathMs, timing.parallelTiles, timing.streamedBlocks);
  else Serial.println("Inference failed. Check the file path, MODEL.BIN, image format and free card space.");
}

// Return the number received. A paused upload times out after four idle seconds.
size_t readSerialBytes(uint8_t *dst, size_t want) {
  size_t got = 0;
  uint32_t lastByte = millis();
  while (got < want && millis() - lastByte < 4000) {
    size_t n = Serial.read(dst + got, want - got);
    if (n) {
      got += n;
      lastByte = millis();
    } else delay(1);
  }
  return got;
}

// A browser sending raw bytes cannot be paused by a board-side error.
// Discard the rest of the failed stream before accepting another command.
void discardUntilIdle() {
  uint8_t discard[256];
  uint32_t lastByte = millis();
  while (millis() - lastByte < 1200) {
    if (Serial.read(discard, sizeof(discard))) lastByte = millis();
    else delay(1);
  }
}

void receiveBmp(uint8_t *header, unsigned initialErrors, uint32_t receiveStart) {
  uint32_t length = uint32_t(header[2]) | (uint32_t(header[3]) << 8) |
                    (uint32_t(header[4]) << 16) | (uint32_t(header[5]) << 24);
  if (readSerialBytes(header + 6, 48) != 48 || length > 2 * 1024 * 1024 ||
      !supportedBmpHeader(header, length)) {
    Serial.println("Invalid BMP upload: expected a 512x512 uncompressed 24-bit BMP.");
    discardUntilIdle();
    return;
  }

  char path[32];
  FILE *file = nullptr;
  for (int i = 0; i < 100; ++i) {
    snprintf(path, sizeof(path), "/sd/RX%02d.BMP", i);
    if (!SD.exists(path + 3)) {
      file = fopen(path, "wb");
      break;
    }
  }
  if (!file) {
    Serial.println("Cannot create the temporary BMP on the TF card.");
    discardUntilIdle();
    return;
  }
  Serial.printf("Receiving BMP: %lu bytes\n", (unsigned long)length);
  static uint8_t chunk[2048];
  uint32_t received = 54;
  bool written = fwrite(header, 1, 54, file) == 54;
  while (written && received < length && uartErrors.load() == initialErrors) {
    size_t want = std::min<size_t>(sizeof(chunk), length - received);
    size_t got = readSerialBytes(chunk, want);
    received += got;
    written = fwrite(chunk, 1, got, file) == got;
    if (got != want) break;
    if ((received - 54) % (256 * 1024) == 0)
      Serial.printf("Received %lu/%lu\n", (unsigned long)received, (unsigned long)length);
  }
  bool closed = fclose(file) == 0;
  if (received == length && written && closed && uartErrors.load() == initialErrors) {
    Serial.printf("BMP received. receive_ms=%lu. Starting inference.\n",
                  (unsigned long)(millis() - receiveStart));
    recognize(path + 4);
  } else {
    Serial.printf("Upload failed after %lu/%lu bytes. Check connection and TF free space.\n",
                  (unsigned long)received, (unsigned long)length);
    discardUntilIdle();
  }
  if (!SD.remove(path + 3)) Serial.println("Could not remove temporary BMP.");
}

void recognizePath(String name) {
  name.trim();
  if (name.isEmpty()) return;
  String ext = name.substring(name.lastIndexOf('.') + 1);
  if (!(ext.equalsIgnoreCase("RGB") || ext.equalsIgnoreCase("BMP")) ||
      name.indexOf('.') < 1 || name.startsWith("/") || name.indexOf("..") >= 0 ||
      name.indexOf("//") >= 0) {
    Serial.println("Expected a relative BMP or RGB path, e.g. a_dataset/test.bmp");
    return;
  }
  for (unsigned i = 0; i < name.length(); ++i) {
    if (!isalnum((unsigned char)name[i]) && !strchr("._-/ +", name[i])) {
      Serial.println("Invalid filename.");
      return;
    }
  }
  recognize(name.c_str());
}

// Try the higher SPI clock on a disposable file before using it for tensors.
// Exclusive creation also protects files left on the card by another program.
bool checkCardTransfer() {
  char path[32];
  int fd = -1;
  for (int i = 0; i < 100; ++i) {
    snprintf(path, sizeof(path), "/sd/SPIT%02d.TMP", i);
    fd = open(path, O_CREAT | O_EXCL | O_RDWR, 0666);
    if (fd >= 0) break;
    if (errno != EEXIST) return false;
  }
  if (fd < 0) return false;
  uint8_t block[512];
  bool ok = true;
  for (unsigned n = 0; n < 8 && ok; ++n) {
    for (unsigned j = 0; j < sizeof(block); ++j) block[j] = uint8_t(j * 73 + n * 37 + (j >> 3));
    ok = write(fd, block, sizeof(block)) == sizeof(block);
  }
  if (close(fd) != 0) ok = false;
  if (ok) {
    fd = open(path, O_RDONLY);
    ok = fd >= 0;
    for (unsigned n = 0; n < 8 && ok; ++n) {
      ok = read(fd, block, sizeof(block)) == sizeof(block);
      for (unsigned j = 0; j < sizeof(block) && ok; ++j)
        ok = block[j] == uint8_t(j * 73 + n * 37 + (j >> 3));
    }
    if (fd >= 0 && close(fd) != 0) ok = false;
  }
  return SD.remove(path + 3) && ok;
}

void setup() {
  Serial.setRxBufferSize(16384);
  Serial.begin(POSE_SERIAL_BAUD);
  Serial.onReceiveError([](hardwareSerial_error_t) { ++uartErrors; });
  delay(1000);
  Serial.printf("loopTask stack: %u bytes\n", (unsigned)getArduinoLoopTaskStackSize());
  SPI.begin(18, 19, 23, kCs);
  uint32_t sdHz = POSE_SD_HZ;
  ready = SD.begin(kCs, SPI, sdHz, "/sd");
  if (sdHz > 4000000 && (!ready || !checkCardTransfer())) {
    SD.end();
    sdHz = 4000000;
    ready = SD.begin(kCs, SPI, sdHz, "/sd");
  }
  if (!ready) {
    Serial.println("SD mount failed. Check wiring/card, then press EN.");
    return;
  }
  Serial.printf("Ready (dual-core kernels). CPU=%u MHz, SD setting=%lu MHz. Send BMP or path.\n",
                (unsigned)getCpuFrequencyMhz(), (unsigned long)(sdHz / 1000000));
}

void loop() {
  if (!ready || !Serial.available()) {
    delay(2);
    return;
  }
  unsigned initialErrors = uartErrors.load();
  uint8_t header[54];
  size_t used = 0;
  String name;
  const uint32_t receiveStart = millis();
  uint32_t lastByte = receiveStart;
  while (millis() - lastByte < 1000) {
    int c = Serial.read();
    if (c < 0) { delay(1); continue; }
    lastByte = millis();
    // A path is printable. A raw BMP starts with BM then its 4-byte
    // little-endian length. Allow binary CR/LF within that length field.
    if (used < 6) header[used++] = uint8_t(c);
    bool possibleBmp = used >= 2 && header[0] == 'B' && header[1] == 'M';
    if (possibleBmp && used == 6 && header[5] == 0) {
      receiveBmp(header, initialErrors, receiveStart);
      return;
    }
    if ((c == '\n' || c == '\r') && !(possibleBmp && used < 6)) break;
    if (name.length() >= 255) {
      Serial.println("Input too long. Send a raw BMP or a TF path.");
      discardUntilIdle();
      return;
    }
    name += char(c);
  }
  recognizePath(name);
}
