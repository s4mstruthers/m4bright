# m4bright

**Studio-quality audiobooks on your Mac.** m4bright enhances audiobook recordings with
local AI speech enhancement and gives you back an M4B with **exactly the same chapters,
tags and cover art**: verified, every time.

- **Local and private.** Everything runs on your Mac. After a one-time model download,
  nothing goes over the network.
- **Built for Apple Silicon.** The AI runs on the Apple GPU through [MLX](https://github.com/ml-explore/mlx),
  audio is encoded with Apple's AudioToolbox AAC, and NumPy uses Apple Accelerate.
- **M4B done properly.** Chapters (times and titles), every tag (including the sort-order and
  iTunes "freeform" tags ffmpeg can't write) and the cover come through, and the result is
  checked against the original before it's saved.
- **A tuning lab.** Try settings on a 30-second sample, flip between original and enhanced
  while it plays, compare spectrograms, keep the best.
- **A native app and a CLI.** Use whichever you prefer: they share one engine.

---

## Install

### The app

Download `m4bright-<version>.dmg` from [Releases](../../releases), open it and drag
**m4bright** to Applications. It's signed and notarized, and it includes everything it needs
(Python, MLX, a minimal FFmpeg). The AI model (710 MB) downloads the first time you render a
sample.

Requires macOS 15 or later on Apple Silicon (M1 or newer). The app includes the Resemble engine;
the ClearVoice engine (which needs PyTorch) is available in the command-line version.

### The command-line tool

```bash
brew install ffmpeg
```

```bash
git clone https://github.com/s4mstruthers/m4bright.git && cd m4bright
```

```bash
conda env create -f environment.yml && conda activate m4bright
```

```bash
pip install -e ".[resemble]"
```

The optional ClearVoice engine needs PyTorch. Its published requirements pin NumPy 1.x and
pull in video tooling it never uses, so install it like this:

```bash
pip install --no-deps clearvoice==0.1.2 && pip install -e ".[clearvoice]"
```

## Use it

### The app

1. Drop an audiobook on the window (or use **File › Add Audiobook…**, or "Open With" in Finder).
2. In **Tune**, drag the highlighted window on the book's loudness map to a moment of normal
   narration, pick your settings and press **Render Sample** (⌘R).
3. Listen. **Space** plays and pauses; **Tab** flips between original and enhanced *while
   playing*, in sync. Render a few variants; each keeps its own card.
4. Choose **Use These Settings**, open **Enhance**, pick a loudness target and press
   **Enhance Book**. You can quit and come back: finished chapters are kept and the next run
   resumes.

### The command line

```bash
m4bright info "My Book.m4b"
```

Shows duration, format, tags, chapters, cover and loudness.

```bash
m4bright preview "My Book.m4b" --start 12:30 --duration 30 --play
```

Writes `before`/`after` WAVs of an excerpt (and plays them). Try `--denoise-only`,
`--strength 0.3`, `--temperature 0.1`, `--treble soft` or `--engine clearvoice` to compare.

```bash
m4bright enhance "My Book.m4b"
```

Enhances the whole book into `My Book.enhanced.m4b`, beside the original (never modifying
it). Options:

| Option | Meaning |
|---|---|
| `--engine resemble\|clearvoice` | AI engine (default `resemble`) |
| `--strength 0–1` | Noise removal before regeneration (default 0.5) |
| `--temperature 0–1` | Generative "creativity"; lower stays closer to the original (default 0.2) |
| `--denoise-only` | Only remove noise, with no generative step (safest, ~6× faster) |
| `--treble full\|soft\|off` | Keep, soften or remove the high frequencies the AI adds |
| `--master acx\|podcast\|none` | Loudness mastering (default `acx`, Audible's spec) |
| `--bitrate 128k` | AAC bit rate (default: original or 128 kbps, whichever is higher) |
| `--chapters 1-3,7` | Only these chapters, as a short book, for testing |
| `--keep-temp` | Keep the chapter cache, so treble or mastering can be changed later in minutes |
| `--device auto\|mps\|cpu` | Where the AI runs |

Interrupted? Run the same command again: it resumes from the last finished chapter.

```bash
m4bright check "My Book.enhanced.m4b" --preset acx
```

Pass/fail against ACX (RMS −23 to −18 dB, peak ≤ −3 dB, noise floor ≤ −60 dB) or podcast loudness.

## How it works

```mermaid
flowchart LR
    A[book.m4b] --> P[probe<br/>ffprobe]
    P --> M[metadata + chapters<br/>FFMETADATA]
    P --> C[cover<br/>bit-exact copy]
    A --> D[decode once, in order<br/>mono float32]
    D --> S[split by chapter<br/>then 10–30 s windows]
    S --> E[AI engine<br/>MLX on the Apple GPU]
    E --> X[crossfade stitch<br/>exact sample count]
    X --> K[(chapter cache<br/>lossless, resumable)]
    K --> L[loudness: 2-pass loudnorm]
    L --> N[AAC via AudioToolbox]
    M --> N
    C --> N
    N --> T[add tags ffmpeg can't write]
    T --> V{verify chapters,<br/>tags, cover, duration}
    V --> O[book.enhanced.m4b]
```

Design choices worth knowing:

- **Exact length.** Every chapter's enhanced audio has exactly as many samples as the
  original (asserted per chapter and for the whole book), so chapter marks stay on the same
  words. Rate-changing engines are handled by mapping absolute sample positions, never
  lengths, so chapters can't drift.
- **No seeking.** FFmpeg's seeking in AAC/MP4 lands hundreds of samples off, by a varying
  amount. m4bright decodes the book once, in order, and hands out exact sample counts.
- **Equal-gain crossfades.** Overlapping windows are two renderings of the same audio, so
  they're correlated. A raised-cosine (equal-gain) crossfade is transparent there, while
  equal-power would add a ~3 dB swell at every join (there's a test that shows it).
- **The file's own timeline.** Some books start their audio slightly after 0 (*The Diary of a
  CEO* starts at 50 ms) and keep chapter times on that timeline. m4bright reproduces the
  lead-in, so chapter times *and* the words under them match.
- **Tags ffmpeg can't write.** Sort-order atoms (`sonm`, `soar`…) and freeform atoms
  (`PUBLISHER`, `LANGUAGE`…) are appended to the finished file's `moov` box directly. Stale
  encoder tags (`iTunSMPB` gapless data, `iTunNORM`) are deliberately dropped.
- **Apple Books chapters.** Covers are re-attached from an extracted file and chapters written
  with a millisecond time base. Otherwise FFmpeg silently drops the QuickTime chapter track
  that Apple Books reads on long books.
- **Memory-aware.** Window length is chosen from your Mac's RAM (10 s windows peak at about
  4.7 GB on a 16 GB Mac). The engine's GPU code was optimised for this (see
  `src/m4bright/engines/_resemble_mlx/__init__.py`).

### Speed (measured)

On a MacBook Pro with an M5 (10-core GPU, 16 GB):

| Mode | Speed | A 6 h 45 min book |
|---|---|---|
| Resemble, full enhancement | ~1.7× real time | ~4 h |
| Resemble, `--denoise-only` | ~11× real time | ~40 min |
| ClearVoice (SE + SR) | ~2.1× real time | ~3 h 15 min |
| Container work alone (decode, encode, verify) | | ~75 s |

Larger GPUs are proportionally faster. Your Mac stays awake while it works (the display may sleep).

## Limitations

- **Generative enhancement can alter or invent sounds** ("hallucination"), especially on
  heavily compressed audio. Listen to samples first. `--denoise-only` never invents anything.
- **Invented treble.** On low-bit-rate books (64 kbps AAC typically has nothing above
  ~10 kHz), the AI fills the empty top octave. Some ears find it slightly bright; `--treble soft`
  or `--treble off` tames or removes it, and a lower `--temperature` makes the result calmer.
- **Heavy room echo** is only partly fixable.
- **Re-encoding to AAC is lossy.** Keep your original.
- **Disk space.** The chapter cache needs roughly 1 GB per 6 hours of audio while working.
- **iCloud Drive.** Books that macOS has offloaded to iCloud are downloaded first; this can
  take a while on a slow connection.
- The app's bundled FFmpeg is LGPL-only, so it can't *write* MP3; MP3 books are saved as M4A.

## Build from source

```bash
swift run --package-path app
```

Runs the app from source, using your `m4bright` conda environment as its engine.

```bash
scripts/build-ffmpeg.sh && scripts/build-engine.sh && scripts/build-app.sh
```

Builds a self-contained, signed `m4bright.app` (into `build/`, or `~/Library/Developer/m4bright`
if the repository is in iCloud Drive, where code signing doesn't work).

To make a notarized DMG locally, store notarization credentials once:

```bash
xcrun notarytool store-credentials m4bright-notary --apple-id <your Apple ID> --team-id <your team ID>
```

```bash
scripts/build-app.sh --release
```

### Releasing

Push a tag such as `v0.1.0`. The **Release** workflow builds FFmpeg, the engine and the app,
signs and notarizes them, and publishes a GitHub Release with the DMG. It needs these
repository secrets: `DEVELOPER_ID_P12` (base64 of your Developer ID Application certificate
and key), `DEVELOPER_ID_P12_PASSWORD`, `NOTARY_KEY_P8` (base64 of an App Store Connect API
key), `NOTARY_KEY_ID` and `NOTARY_ISSUER_ID`.

### Tests

```bash
pytest -q
```

About a hundred tests run in under a minute on synthetic books generated with FFmpeg. None
needs a model download; the AI engine smoke tests skip themselves when the weights aren't
present.

## Credits and licences

m4bright is MIT-licensed. It stands on the shoulders of
[Resemble Enhance](https://github.com/resemble-ai/resemble-enhance) (MIT, Resemble AI), its
[MLX port](https://huggingface.co/multimodalart/resemble-enhance-mlx) (MIT),
[ClearerVoice-Studio](https://github.com/modelscope/ClearerVoice-Studio) (Apache-2.0),
[MLX](https://github.com/ml-explore/mlx) (MIT, Apple) and [FFmpeg](https://ffmpeg.org) (LGPL).
See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for details.
