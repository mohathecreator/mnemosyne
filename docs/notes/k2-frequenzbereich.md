# K2 – Frequenzbereich

## DFT

Die DFT wandelt N Zeitwerte in N Frequenzwerte um, ohne Information zu verlieren. Das Signal wird als Summe von N komplexen Sinusschwingungen dargestellt, die DFT liefert deren Koeffizienten.

X[k] = Σ_{n=0}^{N−1} x[n] · e^(−j·2π·k·n/N),  k = 0 … N−1

Umkehrung: x[n] = (1/N) · Σ_k X[k] · e^(+j·2π·k·n/N)

Mit e^(−jθ) = cos θ − j·sin θ ist X[k] die Korrelation des Signals mit einem Cosinus (Realteil) und einem Sinus (Imaginärteil) der Frequenz k.

- **Betrag |X[k]|:** Stärke der Frequenz k.
- **Phase arg X[k]:** zeitliche Verschiebung dieser Schwingung.

### Frequenz-Bins

Bin k entspricht der Frequenz f_k = k · fs / N.

- Bin-Abstand und Frequenzauflösung: **Δf = fs / N = 1 / T** (T = Fensterdauer)
- Bin 0 = Gleichanteil (0 Hz), Bin N/2 = Nyquist-Frequenz fs/2
- Reelles Eingangssignal: X[N−k] = konj(X[k]). Es gibt N/2 + 1 eindeutige Bins (`np.fft.rfft`). Die Bins oberhalb N/2 sind negative Frequenzen ohne neue Information.
- Amplitude eines Sinus bei exaktem Bin (rechteckiges Fenster): |X[k]| = A·N/2, also A = 2·|X[k]| / N

### Mini-Beispiel (N = 4)

x = [1, 0, −1, 0] (Cosinus mit einem Zyklus pro 4 Samples)

- X[0] = 0
- X[1] = 1 + (−1)·e^(−jπ) = 2
- X[2] = 1 + (−1)·e^(−j2π) = 0
- X[3] = 2 (= konj(X[1]))

Kontrolle: A·N/2 = 1·4/2 = 2.

## FFT

Die FFT ist keine Näherung. Sie liefert dasselbe Ergebnis wie die DFT (bis auf Gleitkomma-Rundung), aber mit O(N log N) statt O(N²) Aufwand.

Cooley-Tukey (Radix-2, N Zweierpotenz):

1. Teile x in Samples mit geradem und mit ungeradem Index.
2. Berechne von beiden Hälften je eine DFT der Größe N/2: E[k] und O[k].
3. Kombiniere mit dem Drehfaktor W = e^(−j2π/N):
   - X[k] = E[k] + W^k · O[k]
   - X[k + N/2] = E[k] − W^k · O[k]
4. Wende das rekursiv an, bis die Größe 1 erreicht ist.

log₂N Ebenen mit je N/2 Butterflies. Für N = 1024: 512 · 10 = 5120 statt ~1.048.576 Operationen, also etwa Faktor 200.

NumPy (pocketfft) unterstützt auch Längen, die keine Zweierpotenz sind. Längen mit kleinen Primfaktoren sind schnell, große Primzahlen langsamer.

### Selbst nachbauen (WP1)

```python
import numpy as np

def dft(x):
    N = len(x)
    n = np.arange(N)
    k = n.reshape(-1, 1)
    W = np.exp(-2j * np.pi * k * n / N)
    return W @ x

x = np.random.randn(256)
assert np.allclose(dft(x), np.fft.fft(x))
```

Danach: FFT-Rekursion selbst schreiben, Ergebnis und Laufzeit gegen `dft` und `np.fft.fft` vergleichen.

## Grenzen der DFT

- **Keine Zeitinformation:** Die DFT liefert das Spektrum des ganzen Fensters. Wann eine Frequenz auftrat, ist nicht erkennbar. Das löst die STFT.
- **Periodizität:** Die DFT behandelt das Fenster, als würde es sich unendlich wiederholen. Das führt zu Spectral Leakage (siehe unten).

## STFT

Die STFT wendet die FFT auf einzelne, überlappende, mit einer Fensterfunktion gewichtete Ausschnitte an:

X[m, k] = Σ_{n=0}^{N−1} x[n + m·H] · w[n] · e^(−j·2π·k·n/N)

Parameter:

| Parameter | Bedeutung |
| --- | --- |
| N (`win_length`) | Fensterlänge in Samples; bestimmt Zeit- und Frequenzauflösung |
| H (`hop_length`) | Schrittweite zwischen zwei Fenstern; bestimmt, wie dicht die Zeitachse abgetastet wird |
| w[n] | Fensterfunktion (z. B. Hann) |
| `n_fft` | FFT-Größe; ist `n_fft` größer als N, wird mit Nullen aufgefüllt (Zero-Padding) |

- Ergebnis: Matrix aus Frequenz-Bins × Zeit-Frames. Die Zahl der Frames ist ohne Padding 1 + ⌊(L − N)/H⌋ (L = Signallänge in Samples). Mit `center=True` (librosa-Standard) wird beidseitig N/2 aufgefüllt, dann sind es 1 + ⌊L/H⌋.
- **Hop-Länge und Zero-Padding ändern die Auflösung nicht.** Sie tasten Zeit- bzw. Frequenzachse nur dichter ab (Zero-Padding interpoliert das Spektrum).
- Überlappung ist nötig, weil das Fenster die Ränder abschwächt. Ohne Überlappung würden Samples am Fensterrand kaum zum Ergebnis beitragen.
- Beispiel Whisper (16 kHz): N = 400 (25 ms), H = 160 (10 ms), also 100 Frames pro Sekunde.

## Zeit-Frequenz-Auflösung

**Frage:** Warum kann ein Spektrogramm nicht gleichzeitig beliebig gute Zeit- und Frequenzauflösung haben?

**Antwort:**

Frequenz ist über Zeit definiert. Zwei Töne bei 100 Hz und 110 Hz unterscheiden sich um 10 Schwingungen pro Sekunde. Man erkennt den Unterschied erst, wenn das Fenster lang genug ist, dass sich beide Töne um einen ganzen Zyklus gegeneinander verschieben, also etwa 0,1 s. Allgemein sind zwei Frequenzen trennbar, wenn |f₁ − f₂| ≳ 1/T.

In der DFT steckt genau das: **Δf = fs / N = 1 / T**. Die Frequenzauflösung ist der Kehrwert der Fensterdauer. Die Zeitauflösung ist die Fensterdauer selbst, denn innerhalb eines Fensters ist nicht lokalisierbar, wann etwas passiert. Also gilt Δt ≈ T und Δf ≈ 1/T, das Produkt ist konstant.

Das ist eine Eigenschaft der Fourier-Transformation, nicht des Algorithmus. Ein sehr kurzer Impuls hat ein breites Spektrum, ein reiner Ton ist zeitlich unendlich ausgedehnt. Kein Verfahren umgeht das. Wavelets verschieben den Kompromiss nur: gute Frequenzauflösung bei tiefen, gute Zeitauflösung bei hohen Frequenzen.

Formal (Gabor-Grenze): Δt · Δf ≥ 1/(4π). Δt und Δf sind die Standardabweichungen der Energieverteilung in Zeit und Frequenz, f in Hz. Gleichheit erreicht nur ein Gauß-Fenster. Die Konstante hängt von der Definition der Breitenmaße ab.

### Beispiel: fs = 16 kHz

| Fenster | Samples | Zeitauflösung | Bin-Abstand Δf |
| --- | --- | --- | --- |
| 5 ms | 80 | ≈ 5 ms | 200 Hz |
| 25 ms | 400 | ≈ 25 ms | 40 Hz |
| 100 ms | 1600 | ≈ 100 ms | 10 Hz |

### Trommelschlag

Ein kurzes Fenster lokalisiert den Schlag zeitlich scharf, zeigt ihn aber breitbandig. Das ist die Frequenzunschärfe des kurzen Fensters und zugleich das Spektrum des Impulses. Ein langes Fenster löst Frequenzen genauer auf, verschmiert aber den Zeitpunkt.

### Bezug zu Sprache

- **Breitband-Spektrogramm** (Fenster ≈ 5 ms): zeigt einzelne Stimmlippen-Pulse als senkrechte Streifen und die Formanten, löst die Harmonischen nicht auf.
- **Schmalband-Spektrogramm** (Fenster ≈ 30–50 ms): zeigt die Harmonischen der Grundfrequenz als waagerechte Linien, verschmiert die Zeit.
- **25 ms** (Whisper) sind der Kompromiss: Sprache ist über etwa 20–30 ms quasi-stationär. Bei einer männlichen Grundfrequenz von ~100 Hz sind die Harmonischen bei 40 Hz Bin-Abstand grenzwertig getrennt.

## Spectral Leakage und Fensterfunktionen

Passt eine Frequenz nicht auf eine ganze Zahl von Zyklen ins Fenster, springt das periodisch fortgesetzte Signal an den Fensterrändern. Dieser Sprung erzeugt Energie in allen Frequenzen. Die Energie eines Tons verschmiert auf Nachbar-Bins: **Spectral Leakage**.

Gegenmittel: Das Signal vor der FFT mit einer Fensterfunktion multiplizieren, die zu den Rändern hin auf null abfällt.

Hann-Fenster:

w[n] = 0,5 · (1 − cos(2π·n / N))  (periodische Variante, wie in STFT-Bibliotheken üblich)

| Fenster | Hauptkeule (Null zu Null) | erste Nebenkeule | Abfall der Nebenkeulen |
| --- | --- | --- | --- |
| Rechteck (kein Fenster) | 2 Bins | ≈ −13 dB | 6 dB/Oktave |
| Hann | 4 Bins | ≈ −31 dB | 18 dB/Oktave |

- Kompromiss: Das Hann-Fenster verringert das Leakage deutlich, verbreitert dafür die Hauptkeule und verschlechtert die Frequenzauflösung leicht.
- Amplitudenkorrektur: Die Fensterung dämpft das Signal. Für die Amplitude gilt A = 2·|X[k]| / Σw[n] (bei Hann ist Σw ≈ N/2).

## Spektrogramm und dB-Skalierung

Das Spektrogramm ist das Betragsquadrat der STFT (Leistung) oder der Betrag, dargestellt über Zeit (x-Achse), Frequenz (y-Achse) und Pegel (Farbe). Die Phase wird verworfen.

Umrechnung in dB:

- Leistung: 10 · log₁₀(|X|²)
- Betrag: 20 · log₁₀(|X|)  (identisches Ergebnis)

Warum logarithmisch:
- Die Pegel in Sprache umfassen viele Größenordnungen. Linear dargestellt wären nur die lautesten Komponenten sichtbar, leise Frequenzanteile (Frikative, Rauschboden) verschwinden.
- Die menschliche Lautstärkewahrnehmung ist näherungsweise logarithmisch.

Praxis:
- Epsilon im Logarithmus gegen log(0).
- Dynamikbereich begrenzen (`top_db`, z. B. 80 dB unter dem Maximum), sonst dominiert das Rauschen die Darstellung.
- Referenzwert festlegen (`ref`): maximaler Wert des Spektrogramms oder Vollaussteuerung (dBFS).

## Kontrollfrage

Beantwortet im Abschnitt „Zeit-Frequenz-Auflösung". Der Block gilt erst als abgeschlossen, wenn die Antwort in eigenen Worten formuliert ist und WP1-Experiment 2 (Fenster 5 / 25 / 100 ms) die Tabelle oben reproduziert hat.
