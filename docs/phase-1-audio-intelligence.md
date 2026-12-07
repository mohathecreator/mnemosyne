# Phase 1 – Audio Intelligence

Ziel: Python-System, das Mikrofon-Audio aufnimmt, Sprachsegmente per VAD erkennt, segmentweise transkribiert und messbar bewertet wird.

Kein ROS 2, keine Speaker Recognition, keine Datenbank, kein LLM.

## 1. Scope

In Scope:
- Audio-Aufnahme und -Wiedergabe, WAV-I/O
- Signalanalyse: Wellenform, FFT, Spektrogramm, Mel-Spektrogramm, MFCC
- VAD: Energie-Baseline und Silero VAD
- Segmentierung (Start/Ende einer Äußerung)
- ASR mit Whisper (faster-whisper)
- Evaluation: WER, Real-Time-Factor, VAD-Precision/Recall, Latenz

Out of Scope (bewusst):
- Speaker Embeddings (Phase 2)
- Diarization (Phase 2+)
- Noise Reduction als Pflicht (nur Experiment)
- Streaming-ASR mit Partial Results
- Mikrofonarrays, Beamforming

## 2. Wissensblöcke

Jeder Block endet mit einer Kontrollfrage. Nicht beantwortbar = Block nicht abgeschlossen.

### K1 – Digitales Audio
- Sampling, Sampling Rate, Nyquist-Theorem, Aliasing
- Quantisierung, Bit-Tiefe, int16 vs. float32 (Wertebereich −1…1)
- Mono/Stereo, Kanäle, Frames vs. Samples
- Clipping, Dynamikbereich, dBFS

Kontrollfrage: Warum reichen 16 kHz für Sprache, und was passiert beim Downsampling von 48 kHz auf 16 kHz ohne Tiefpassfilter?

### K2 – Frequenzbereich
- Fourier-Transformation (DFT/FFT), Betrag und Phase
- STFT: Fensterlänge, Hop-Länge, Fensterfunktion (Hann), Spectral Leakage
- Zeit-Frequenz-Auflösung: Trade-off zwischen Fensterlänge und Frequenzauflösung
- Spektrogramm, Log-Skalierung (dB)

Kontrollfrage: Warum kann ein Spektrogramm nicht gleichzeitig beliebig gute Zeit- und Frequenzauflösung haben?

### K3 – Sprachspezifische Merkmale
- Mel-Skala, Mel-Filterbank, Log-Mel-Spektrogramm
- MFCC = DCT des Log-Mel-Spektrums; warum die DCT?
- Typische Sprachparameter: 25 ms Fenster, 10 ms Hop, 80 Mel-Bänder (Whisper: 80, large-v3: 128)
- Grundfrequenz, Formanten, stimmhaft/stimmlos

Kontrollfrage: Warum arbeiten moderne ASR-Modelle auf Log-Mel-Features statt auf rohen Samples oder MFCC?

### K4 – Voice Activity Detection
- Energie-/Zero-Crossing-Verfahren und ihre Schwächen (Rauschen, leise Sprache)
- Neuronale VAD (Silero): Eingabe pro Chunk, Ausgabe Sprachwahrscheinlichkeit
- Segmentierungslogik: Schwellwert, Hysterese, min_speech, min_silence, Pre-Roll, Hangover
- False Positive vs. False Negative: Was kostet abgeschnittener Satzanfang, was kostet Rauschen als Sprache?

Kontrollfrage: Warum reicht ein einzelner Schwellwert auf der Frame-Wahrscheinlichkeit nicht für saubere Segmente?

### K5 – ASR / Whisper
- Encoder-Decoder-Transformer, 30-s-Fenster, Log-Mel-Eingabe
- Modellgrößen (tiny … large), Trade-off Genauigkeit/Geschwindigkeit/RAM
- Quantisierung (int8, float16), CTranslate2
- Sprachdetektion, `language`-Parameter, `initial_prompt`
- Halluzinationen bei Stille/Rauschen, `condition_on_previous_text`, `no_speech_prob`
- Whisper ist nicht nativ streamingfähig: Äußerungs-Segmente statt Dauerstream

Kontrollfrage: Warum halluziniert Whisper auf Stille, und welche zwei Maßnahmen reduzieren das?

### K6 – Evaluation
- WER = (S + D + I) / N, Normalisierung (Groß-/Kleinschreibung, Satzzeichen, Zahlen) vor der Messung
- Real-Time-Factor = Verarbeitungszeit / Audiodauer
- VAD: Precision, Recall, Frame-basiert vs. Segment-basiert
- Latenz: Ende der Äußerung bis Transkript verfügbar
- Messfehler vermeiden: Warm-up, mehrere Läufe, Median statt Einzelwert, Hardware dokumentieren

Kontrollfrage: Warum ist ein WER-Vergleich ohne einheitliche Textnormalisierung wertlos?

## 3. Stack

| Zweck | Wahl | Anmerkung |
| --- | --- | --- |
| Python | 3.12 | Geringste Reibung mit PyTorch/CTranslate2-Wheels |
| Paketverwaltung | uv + `pyproject.toml` | Gelockte Abhängigkeiten, reproduzierbar |
| Aufnahme/Wiedergabe | `sounddevice` | PortAudio-Binding; Callback-API für Streaming |
| Datei-I/O | `soundfile` | WAV/FLAC lesen/schreiben |
| Analyse | `numpy`, `scipy`, `librosa`, `matplotlib` | Erst selbst per `numpy` STFT bauen, dann gegen `librosa` prüfen |
| VAD | `silero-vad` (PyTorch) | Chunks: 512 Samples bei 16 kHz |
| ASR | `faster-whisper` | Baseline-Modell `small`, Vergleich `tiny`/`base`/`medium` |
| WER | `jiwer` | |
| Tests | `pytest` | |
| Lint/Format | `ruff` | |
| Notebooks | `jupyter` | Nur für Exploration, nicht für Kernlogik |

Festgelegter Audio-Vertrag für das gesamte Projekt: **16 kHz, mono, float32, Bereich −1…1**. Jede Komponente akzeptiert und liefert dieses Format. Resampling und Konvertierung passieren ausschließlich an der Systemgrenze (Mikrofon-Eingang, Datei-Eingang).

## 4. Arbeitspakete

Reihenfolge verbindlich. Jedes Paket hat ein Ergebnis und Abnahmekriterien.

### WP0 – Projekt-Setup
- Repo-Struktur, `pyproject.toml`, `ruff`, `pytest`, `.gitignore` (Audio-Daten, Modelle, `.venv`)
- Abnahme: `uv run pytest` läuft (auch mit einem Dummy-Test), `uv run ruff check` ist grün

### WP1 – Audio-Grundlagen-Notebook
- Aufnehmen, speichern, laden, abspielen
- Wellenform, Betrags-Spektrum, Spektrogramm, Mel-Spektrogramm, MFCC darstellen
- Experimente:
  1. Gleiches Signal bei 48 → 16 → 8 kHz: Spektrogramm vergleichen, Aliasing erzeugen und beobachten
  2. STFT-Fenster 5 ms / 25 ms / 100 ms: Zeit- vs. Frequenzauflösung dokumentieren
  3. Vokal vs. Zischlaut („a" vs. „s") im Spektrum
  4. Ruhige Umgebung vs. Lüfter/Straßenlärm: Rauschboden messen (dBFS)
- STFT einmal selbst mit `numpy` implementieren und gegen `librosa.stft` verifizieren
- Ergebnis: `notebooks/01_audio_basics.ipynb`
- Abnahme: Eigene STFT weicht von librosa um < 1e-4 ab (bei identischen Parametern); alle vier Experimente mit je 2–3 Sätzen Befund

### WP2 – VAD
- Energie-VAD (RMS pro 32-ms-Frame, Schwellwert relativ zum geschätzten Rauschboden)
- Silero VAD auf denselben Aufnahmen
- Segmentierer als Zustandsautomat: `IDLE → SPEECH → HANGOVER → IDLE`, mit Pre-Roll-Puffer
- Ergebnis: `mnemosyne/audio/vad.py`, `mnemosyne/audio/segmenter.py`
- Abnahme: Auf 10 selbst aufgenommenen Clips (leise, laut, mit Rauschen, mit Pausen mitten im Satz) liegen Segmentgrenzen nach manueller Annotation; Precision/Recall für Energie-VAD und Silero stehen im Vergleich; Satzanfänge werden nicht abgeschnitten

### WP3 – ASR
- `faster-whisper` auf Dateien: Modellgrößen und Sprachen (Deutsch, Englisch) vergleichen
- WER mit `jiwer` und fester Normalisierungsfunktion
- RTF und Speicherbedarf pro Modell messen
- Halluzinationen auf Stille/Rauschen gezielt provozieren und per `no_speech_prob`/VAD-Vorfilter unterdrücken
- Ergebnis: `mnemosyne/asr/whisper.py`, `evaluation/asr_eval.py`
- Abnahme: Ergebnistabelle (Modell × Sprache: WER, RTF, RAM) auf mindestens 20 Äußerungen mit Referenztext

### WP4 – Live-Pipeline
- Mikrofon-Callback → Ringpuffer → VAD (Chunks à 512 Samples) → Segmentierer → ASR → Ausgabe
- Aufnahme und Verarbeitung in getrennten Threads/Queues; der Audio-Callback darf nie blockieren
- Saubere Schnittstellen (z. B. `AudioChunk`, `SpeechSegment`, `Transcript` als Dataclasses), Kernlogik ohne Hardware-Abhängigkeit testbar
- Ergebnis: `mnemosyne/pipeline.py`, CLI `python -m mnemosyne.cli listen`
- Abnahme: Live-Sprechen erzeugt Transkripte; Latenz (Ende der Äußerung → Text) wird je Äußerung geloggt; Pipeline läuft 10 Minuten ohne Buffer-Overrun

### WP5 – Evaluation und Dokumentation
- Zusammenfassender Bericht in `docs/experiments/phase-1-report.md`
- Inhalt: Problemstellung, Methode, Ergebnisse (Tabellen/Plots), Limitationen, offene Fragen für Phase 2
- Abnahme: Alle Zahlen reproduzierbar per Skript aus `evaluation/`

## 5. Repo-Struktur (Phase 1)

```
mnemosyne/
├── docs/
│   ├── phase-1-audio-intelligence.md
│   └── experiments/
├── notebooks/
├── mnemosyne/
│   ├── audio/        # io.py, features.py, vad.py, segmenter.py
│   ├── asr/          # whisper.py
│   ├── pipeline.py
│   └── cli.py
├── evaluation/
├── tests/
├── data/             # gitignored: Aufnahmen, Referenztexte lokal
├── pyproject.toml
└── README.md
```

## 6. Testdaten

- Eigene Aufnahmen: 20–30 Äußerungen, DE und EN, Referenztext selbst getippt, unterschiedliche Bedingungen (ruhig, Hintergrundgeräusch, Abstand zum Mikrofon)
- Ergänzend: kleine Stichprobe aus LibriSpeech `test-clean` für reproduzierbare englische WER-Werte
- Aufnahmen enthalten biometrische Stimmdaten: nicht committen, nur eigene Stimme oder Stimmen mit ausdrücklicher Einwilligung

## 7. Typische Fehlerquellen

- Falsche Sampling Rate: Mikrofon liefert 44.1/48 kHz, Modell erwartet 16 kHz → stille Qualitätsverluste. Rate immer prüfen und explizit resamplen.
- int16/float32 verwechselt → Signal um Faktor 32768 falsch skaliert.
- Silero VAD erhält falsche Chunk-Größe → Fehler oder unbrauchbare Wahrscheinlichkeiten.
- Audio-Callback führt Inferenz aus → Aussetzer. Callback schreibt nur in eine Queue.
- `faster-whisper` mit `vad_filter=True` und eigener VAD gleichzeitig → Effekte nicht mehr zuordenbar. Erst eigene VAD verstehen, dann vergleichen.
- Erste Whisper-Inferenz ist langsam (Modell-Laden, Warm-up) → nicht in RTF einrechnen.
- WER ohne Normalisierung ("Hallo," ≠ "hallo") → verfälscht Ergebnis.
- Noise Reduction vor ASR verbessert nicht zwingend, kann verschlechtern → nur mit A/B-Messung einsetzen.

## 8. Schnittstellen für spätere Phasen

Entscheidungen jetzt, damit Phase 2 und 6 nicht umbauen müssen:
- `SpeechSegment` trägt Audio (16 kHz mono float32), Start-/Endzeit und Quell-Zeitstempel. Phase 2 hängt daran Speaker Embeddings.
- Pipeline-Stufen sind Funktionen/Klassen mit klarer Ein-/Ausgabe, keine globalen Zustände. In Phase 6 wird jede Stufe zu einem ROS-2-Node.
- Zeitstempel überall in Sekunden relativ zum Aufnahmestart (monotone Uhr).

## 9. Definition of Done

- WP0–WP5 abgenommen
- Alle Wissensblock-Kontrollfragen schriftlich beantwortet (in `docs/experiments/` oder Notebook-Markdown)
- Live-Demo läuft reproduzierbar von einem frischen Clone mit `uv sync`
- Bericht enthält mindestens: VAD-Vergleich, WER/RTF-Tabelle, Latenzmessung
