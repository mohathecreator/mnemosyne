# K1 – Digital Audio

## Nyquist-Shannon sampling theorem

A band-limited continuous signal can be reconstructed perfectly from its samples if the sampling rate is more than twice its highest frequency:

fs > 2 · f_max

- Nyquist rate: 2 · f_max (the minimum required sampling rate)
- Nyquist frequency: fs / 2 (the highest frequency a given sampling rate can represent)
- Within this limit, sampling itself loses no information. Information is lost only through quantization (see below) and through frequencies above fs / 2.
- Perfect reconstruction assumes a band-limited signal and ideal interpolation; real systems approximate this with filters.
- Without the theorem, converting analog signals to digital ones would be error-prone.

## Sampling and sampling rate

A sample is the amplitude (height of the wave) of a signal at one specific point in time. Sampling discretizes the **time axis**.

The sampling rate is the number of samples per second (per channel) that a digital audio system captures or plays back. A higher rate raises the highest representable frequency (fs / 2). It does **not** make the amplitude more precise; that is the job of the bit depth.

Pros of higher rates:
- Captures transients more accurately
- Easier to design filters that do not affect the audible range
- Some argue that harmonics above 20 kHz affect perception
- Useful during recording and mixing

Cons:
- Humans cannot hear above ~20 kHz (less with age)
- Properly implemented 44.1 kHz is transparent in blind listening tests
- 192 kHz files are 4x larger than 48 kHz files
- Ultrasonic content can cause intermodulation distortion

## Quantization

Quantization discretizes the **amplitude axis**. Each sample value is rounded to the nearest of a fixed set of allowed levels. Sampling plus quantization together give PCM (pulse-code modulation).

- Step size for range [-1, 1] with N bits: Δ = 2 / 2^N
- Rounding error is at most ±½ Δ (±½ LSB)
- The error behaves like noise (quantization noise). It is the only information loss in the sampling chain (for a band-limited signal).
- Plotted as a staircase, the steps in amplitude come from quantization; the steps in time come from the sampling.

## Aliasing

Aliasing occurs when a signal contains frequencies above fs / 2. Those frequencies are mirrored into the representable band and appear as lower frequencies.

Example: a 10 kHz tone sampled at fs = 16 kHz appears as 6 kHz (16 − 10).

- The aliased component is indistinguishable from real content and cannot be removed afterwards.
- The theorem tells you when aliasing occurs; it is not the solution.
- Solution: an anti-aliasing low-pass filter before sampling or downsampling (see below).

## Bit depth

The number of bits per sample. It determines how finely the amplitude of a sample can be represented: 2^N levels.

- Higher bit depth means lower quantization noise and higher dynamic range.
- Dithering, noise shaping and oversampling can reduce the audible effect of quantization error without changing the bit depth.

## int16 vs float32

int16:
- 16 bits, whole numbers only
- Range: −32768 to **+32767** (2^16 = 65536 levels)
- Common format of WAV files and microphone drivers

float32:
- 32 bits: 1 sign bit, 8 exponent bits, 23 stored mantissa bits (24 bits of precision)
- Stores fractions; precision is relative to the magnitude of the value
- Representable range far beyond [-1, 1]; values outside [-1, 1] clip when converted back to int16 or sent to the output
- Standard format for ML pipelines

Conversion int16 → float32: `x_float = x_int16 / 32768`. Confusing the two formats scales the signal by a factor of 32768.

## Mono and stereo

Mono and stereo describe how many audio channels a signal has.

Mono:
- One channel
- On headphones the same sound plays on both sides
- No left/right difference

Stereo:
- Two independent channels (left, right)
- Each channel can carry different audio data
- Creates a spatial impression (for example instrument left, voice right)

Both channels are sampled at the **same instants**. At 44.1 kHz stereo there are 44100 time points per second with 2 samples each, so the data volume is twice that of mono.

## Channels

A channel is one audio track that can carry its own audio data.

## Frames

A frame is one sample per channel at the same point in time. Mono: 1 sample per frame. Stereo: 2 samples per frame.

The word "frame" has three meanings in this project:

| Context | Meaning |
| --- | --- |
| PortAudio / sounddevice | One time point across all channels |
| STFT | A window of N samples |
| VAD | A chunk of 512 samples at 16 kHz |

Keep these terms apart in code and names.

## Clipping

Clipping occurs when a signal exceeds the maximum representable amplitude. The value is cut off at the limit, for example 1.2 → 1.0 for a range of [-1.0, 1.0].

- The information above the limit is lost irreversibly.
- Hard clipping adds harmonic distortion.

## Dynamic range

The difference between the loudest and the quietest signal that a system can represent. The larger it is (in dB), the larger the difference between loud and quiet.

For an ideal N-bit PCM system (full-scale sine):

DR ≈ 6.02 · N + 1.76 dB

- Each bit doubles the number of levels: 20 · log10(2) ≈ 6.02 dB
- 16 bit: ≈ 98.1 dB
- 24 bit: ≈ 146.2 dB

## dBFS (decibels full scale)

dBFS measures digital audio levels relative to the maximum possible digital amplitude.

0 dBFS = maximum digital level. Values are typically zero or negative.

L_dBFS = 20 · log10(|x|)  (for float values normalized to full scale 1.0)

| Level | Amplitude | Meaning |
| --- | --- | --- |
| 0 dBFS | 1.0 | Maximum possible level |
| −6 dBFS | ≈ 0.50 | Half the amplitude |
| −12 dBFS | ≈ 0.25 | Even lower |
| −24 dBFS | ≈ 0.063 | Much quieter |
| −60 dBFS | 0.001 | Very quiet |

- Distinguish peak level and RMS level. A full-scale sine has a peak of 0 dBFS and an RMS of ≈ −3.01 dBFS.
- When measuring noise floors use RMS, and add a small epsilon inside the logarithm to avoid log(0).

## Low-pass filter

A filter that passes low frequencies and attenuates or removes high frequencies above a set cutoff frequency.

When downsampling to a new rate fs_new, the highest representable frequency is fs_new / 2. Everything above it would be mirrored into the band (aliasing). Therefore:

1. Low-pass filter first, with a cutoff somewhat below fs_new / 2 (real filters have a transition band).
2. Then discard samples.

In practice, use `scipy.signal.resample_poly` or `librosa.resample`; both include the filter.

## Control question

**Why are 16 kHz enough for speech?**
16 kHz sampling gives a Nyquist frequency of 8 kHz, well below the 20 kHz limit of human hearing, so hearing range is not the reason. The information relevant for intelligibility lies below roughly 4–8 kHz: formants and most phonemes. Telephony uses about 300–3400 Hz at 8 kHz sampling and stays intelligible. Fricatives (s, f) carry energy above 8 kHz, but losing it has little effect on ASR and speaker embeddings. Whisper, Silero VAD and ECAPA-TDNN are trained on 16 kHz audio, which makes it the practical standard for this project.

**What happens when downsampling from 48 kHz to 16 kHz without a low-pass filter?**
All components between 8 and 24 kHz are mirrored into the 0–8 kHz band. For example, 10 kHz appears as 6 kHz, 12 kHz as 4 kHz and 20 kHz as 4 kHz. Fan noise, electronic noise and ultrasonic content land in the speech band and cannot be removed afterwards.
