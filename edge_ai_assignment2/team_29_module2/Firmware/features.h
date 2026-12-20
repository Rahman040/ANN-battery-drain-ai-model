
#pragma once
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct FeatCfg {
  int fs = 16000, win = 480, hop = 320, nfft = 512, mels = 40, mfcc = 0;
};

class FeaturePipeline {
 public:
  FeatCfg c;
  bool ok = false;

  bool begin(const FeatCfg &cfg) {
    end();
    c = cfg;

    if (c.nfft < 16 || c.nfft > 2048 ||
        (c.nfft & (c.nfft - 1)) ||
        c.win > c.nfft || c.win < 2 ||
        c.hop < 1 || c.mels < 1 || c.mels > 128 ||
        c.mfcc < 0 || c.mfcc > c.mels) return false;

    nb = c.nfft / 2 + 1;

    window = alloc(c.win);
    re = alloc(c.nfft);
    im = alloc(c.nfft);
    pw = alloc(nb);
    melw = alloc((size_t)c.mels * nb);
    melv = alloc(c.mels);

    if (c.mfcc) dct = alloc((size_t)c.mfcc * c.mels);

    if (!window || !re || !im || !pw || !melw || !melv ||
        (c.mfcc && !dct)) {
      end();
      return false;
    }

    // Symmetric Hann window (same as numpy.hanning)
    for (int n = 0; n < c.win; n++) {
      window[n] = 0.5f - 0.5f *
        cosf(2.0f * (float)M_PI * n / (c.win - 1));
    }

    // HTK mel filterbank
    auto hz2mel = [](double f) {
      return 2595.0 * log10(1.0 + f / 700.0);
    };

    auto mel2hz = [](double m) {
      return 700.0 * (pow(10.0, m / 2595.0) - 1.0);
    };

    double m0 = hz2mel(20.0);
    double m1 = hz2mel(c.fs / 2.0);

    double *edge = (double *)malloc(sizeof(double) * (c.mels + 2));
    if (!edge) {
      end();
      return false;
    }

    for (int i = 0; i < c.mels + 2; i++) {
      edge[i] = mel2hz(
        m0 + (m1 - m0) * i / (c.mels + 1)
      );
    }

    for (int m = 0; m < c.mels; m++) {
      for (int k = 0; k < nb; k++) {
        double f = (double)k * c.fs / c.nfft;
        double lo = edge[m];
        double ce = edge[m + 1];
        double hi = edge[m + 2];
        double w = 0;

        if (f > lo && f <= ce)
          w = (f - lo) / (ce - lo);
        else if (f > ce && f < hi)
          w = (hi - f) / (hi - ce);

        melw[(size_t)m * nb + k] = (float)w;
      }
    }

    free(edge);

    // Orthonormal DCT-II
    for (int q = 0; q < c.mfcc; q++) {
      for (int m = 0; m < c.mels; m++) {
        dct[(size_t)q * c.mels + m] =
          (float)(
            (q == 0 ? sqrt(1.0 / c.mels) : sqrt(2.0 / c.mels)) *
            cos(M_PI * q * (2 * m + 1) / (2.0 * c.mels))
          );
      }
    }

    ok = true;
    return true;
  }

  int outSize() const {
    return c.mfcc ? c.mfcc : c.mels;
  }

  void compute(const float *frame, float *out) {
    // Apply window and zero-pad
    for (int n = 0; n < c.win; n++) {
      re[n] = frame[n] * window[n];
      im[n] = 0;
    }

    for (int n = c.win; n < c.nfft; n++) {
      re[n] = 0;
      im[n] = 0;
    }

    // Fast radix-2 FFT
    dft();

    // Power spectrum
    for (int k = 0; k < nb; k++) {
      pw[k] = (re[k] * re[k] + im[k] * im[k]) / c.nfft;
    }

    // Mel filterbank and logarithm
    for (int m = 0; m < c.mels; m++) {
      const float *w = melw + (size_t)m * nb;
      float s = 0;

      for (int k = 0; k < nb; k++) {
        s += w[k] * pw[k];
      }

      melv[m] = 10.0f *
        log10f(s > 1e-10f ? s : 1e-10f);
    }

    if (!c.mfcc) {
      memcpy(out, melv, sizeof(float) * c.mels);
      return;
    }

    // DCT coefficients
    for (int q = 0; q < c.mfcc; q++) {
      const float *d = dct + (size_t)q * c.mels;
      float s = 0;

      for (int m = 0; m < c.mels; m++) {
        s += d[m] * melv[m];
      }

      out[q] = s;
    }
  }

  void end() {
    float **ps[] = {
      &window, &re, &im, &pw, &melw, &melv, &dct
    };

    for (auto p : ps) {
      free(*p);
      *p = nullptr;
    }

    ok = false;
  }

  ~FeaturePipeline() {
    end();
  }

 private:
  int nb = 0;

  float *window = nullptr;
  float *re = nullptr;
  float *im = nullptr;
  float *pw = nullptr;
  float *melw = nullptr;
  float *melv = nullptr;
  float *dct = nullptr;

  static float *alloc(size_t n) {
    return (float *)malloc(sizeof(float) * n);
  }

  // In-place radix-2 Cooley-Tukey FFT
  void dft() {
    const int N = c.nfft;

    // Bit-reversal permutation
    int j = 0;

    for (int i = 1; i < N; i++) {
      int bit = N >> 1;

      while (j & bit) {
        j ^= bit;
        bit >>= 1;
      }

      j ^= bit;

      if (i < j) {
        float t = re[i];
        re[i] = re[j];
        re[j] = t;

        t = im[i];
        im[i] = im[j];
        im[j] = t;
      }
    }

    // FFT butterfly stages
    for (int len = 2; len <= N; len <<= 1) {
      const float angle = -2.0f * (float)M_PI / len;
      const float wr0 = cosf(angle);
      const float wi0 = sinf(angle);
      const int half = len >> 1;

      for (int i = 0; i < N; i += len) {
        float wr = 1.0f;
        float wi = 0.0f;

        for (int k = 0; k < half; k++) {
          const int u = i + k;
          const int v = u + half;

          const float vr = re[v] * wr - im[v] * wi;
          const float vi = re[v] * wi + im[v] * wr;

          const float ur = re[u];
          const float ui = im[u];

          re[u] = ur + vr;
          im[u] = ui + vi;

          re[v] = ur - vr;
          im[v] = ui - vi;

          const float next_wr = wr * wr0 - wi * wi0;
          wi = wr * wi0 + wi * wr0;
          wr = next_wr;
        }
      }
    }
  }
};
