#pragma once

struct ConvTiming {
  unsigned streamedBlocks = 0;
  unsigned parallelTiles = 0;
  unsigned mathMs = 0;
};

// Pass a newly created empty directory reserved for this run's tensor files.
bool runPose(const char *modelPath, const char *imagePath, const char *scratchDir,
             int &yaw, int &pitch, void (*report)(int, int), void (*yieldRow)(),
             ConvTiming *timing = nullptr);
