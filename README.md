# Scholia Serif

An OpenType academic serif typeface built on [Liberation Serif](https://github.com/liberationfonts/liberation-fonts) that flags common AI writing patterns and displays inline edit cues directly inside the font shaper. It uses standard `GSUB` (`calt`, `liga`) and `COLRv0` tables, so it works in browsers, Word, LibreOffice, and XeLaTeX/LuaLaTeX with no extensions or JavaScript.

## How it works

| Signal | Style | Meaning |
| :--- | :--- | :--- |
| Tier 1 | Solid red underline (`#DC2626`) | High-confidence AI phrasing (433 exact and template rules) |
| Tier 2 | Dashed amber underline (`#F59E0B`) | Moderate tells or a second soft word on the same line (22 words) |
| Inline cue | Bold colored superscript (`liga`) | Attached to the trailing space or punctuation so the cursor stays before the cue |

Inline cues use three colors across 50 suggestions:

- **Teal (`#0F766E`)**: direct word swap (`uses`, `key`, `carefully`)
- **Indigo (`#4338CA`)**: paraphrase goal (`state effect`, `cite metrics`)
- **Crimson (`#BE123C`)**: remove (`hype`, `filler`)

Underlines and cues are editing signals, not proof of authorship.

## Usage

### Web

```css
@font-face {
  font-family: "Scholia Serif";
  src: url("dist/ScholiaSerif.woff2") format("woff2");
}

.draft {
  font-family: "Scholia Serif", Georgia, serif;
  font-feature-settings: "calt" 1, "liga" 1;
  white-space: break-spaces;
}
```

Use `"liga" 0` to keep underlines without inline cues.

### XeLaTeX / LuaLaTeX

```tex
\usepackage{fontspec}
\setmainfont{ScholiaSerif.ttf}[
  Path = ./dist/,
  Contextuals = Alternate,
  Ligatures = Common
]
```

### Desktop

Install `dist/ScholiaSerif.ttf` (526.4 KB; web font is 164.0 KB `.woff2`, 2,965 glyphs).

## Benchmarks

Evaluated with HarfBuzz (`hb-shape`) on 8,733 held-out abstracts from [RAID](https://huggingface.co/datasets/liamdugan/raid) and [CHEAT](https://github.com/botianzhe/CHEAT), using excess-vocabulary priors from [Kobak et al.](https://github.com/berenslab/llm-excess-vocab).

| Threshold | AI-generated | Human FPR |
| :--- | ---: | ---: |
| 1+ flag (T1 + T2) | 66.95% | 4.19% |
| 1+ flag (T1 red only) | 58.43% | 2.65% |
| 2+ flags (T1 + T2) | 33.57% | 0.41% |

- **By source (1+ flag)**: `CHEAT gen` 67.31%, `RAID AI` 66.67%, `CHEAT polish` 32.25%, `CHEAT human` 4.09%, `RAID human` 5.08%.
- **RAID by model (1+ flag)**: `llama-chat` 96.0%, `chatgpt` 83.3%, `gpt4` 79.7%, `mistral-chat` 72.7%, `mpt-chat` 72.7%, `cohere-chat` 53.0%, `gpt3` 9.3%.
- **Shaping speed**: 0.535 ms per abstract (~280k words/sec).

## Build from source

Requires Python 3.11+, [uv](https://docs.astral.sh/uv/), HarfBuzz (`hb-shape`), and Liberation Serif (Regular and Bold). Training requires local RAID, CHEAT, and Kobak data under `data/`.

```bash
uv sync
uv run scripts/train_phrases.py
uv run scripts/build_font.py
uv run scripts/eval_font.py
```

## Files

- `docs/index.html`: static specimen page and type tester
- `dist/`: compiled fonts (`ScholiaSerif.ttf`, `ScholiaSerif.woff2`), phrase/soft-word lists, and benchmark report
- `scripts/train_phrases.py`: phrase and soft-pair selection
- `scripts/build_font.py`: `COLRv0` and `GSUB` font compiler
- `scripts/eval_font.py`: held-out HarfBuzz evaluation

