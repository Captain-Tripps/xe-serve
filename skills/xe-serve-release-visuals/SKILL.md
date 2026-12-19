---
name: xe-serve-release-visuals
description: Use when creating or reviewing xe-serve release charts, social cards, README graphics, ffmpeg demo videos, or social/release announcements — covering the 2x Chromium HTML/SVG design system and 5 hard truth/provenance gates.
---

# xe-serve release visuals & consumer storytelling

> **Jump:** §1 2× HTML/SVG & `ffmpeg` pipeline · §2 Visual tokens & figure anatomy · §3 Five hard truth & visual gates · §4 Release asset kit & plain-text copy rules

Every asset must be understood by an Intel Arc owner in **5 seconds** (one takeaway, plain-English headline, honest Win-vs-Lose trade-offs) while upholding `xe-serve-contracts §6`.

## 1. Rendering pipeline (never default to raw `matplotlib` walls)

- **Static PNGs (`2×` DPI Swiss-editorial HTML/CSS + inline SVG → headless Chromium / Playwright):** load every number directly from verified JSON receipts (`tools/xe_release_bench.py`, KL suites), never hand-typed:
  ```bash
  chromium --headless=new --disable-gpu --hide-scrollbars --no-first-run --disable-extensions \
    --font-render-hinting=none --force-device-scale-factor=2 --window-size=1440,860 \
    --screenshot=docs/assets/<name>.png file:///abs/path/to/figure.html
  ```
- **Motion explainers (`ffmpeg` `.mp4` + 2-pass palette `.gif` for zero-stall prefill / warm-cache pacing):**
  ```bash
  ffmpeg -y -framerate 30 -i frames/f_%04d.png -c:v libx264 -pix_fmt yuv420p -crf 18 -movflags +faststart demo.mp4
  ffmpeg -y -framerate 20 -i frames/f_%04d.png -vf "scale=900:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse" demo.gif
  ```

## 2. Dark-canvas tokens & 6-part figure anatomy

| Role | Hex | Usage |
|---|---|---|
| Canvas / Panel | `#090D14` / `#101622` | Full-bleed dark canvas; panels use `1px solid #1E293B` (`border-radius: 6px`), `40–56 px` outer margins |
| Primary / Muted text | `#F1F5F9` / `#8B9BB4` (`#5B6B84`) | Tabular grotesque (`'tnum' 1`) for copy/numbers; no-ligature monospace for badges/ticks/flags |
| Baseline / New hero | `#475569` / `#22D3EE` (`#3B82F6`) | Prior release dashed/slate; new release cyan/cobalt with direct endpoint labels (no detached legends) |
| Native / Sim / Rejected | `#10B981` / `#F59E0B` / `#F43F5E` | Emerald `NATIVE SILICON` · Amber `VRAM-CAP SIM ON B70` or `COMING NEXT` · Coral stalls / `NC2 REJECTED` |

**Anatomy:** **(1)** Monospace eyebrow (`XE-SERVE V0.17.0 · FULL CONTEXT SCALING`) → **(2)** 1-line human outcome headline (*never* raw kernel symbol names) → **(3)** 1–2 line plain-English subtitle + flag → **(4)** top-right provenance (`NATIVE` vs `VRAM-CAP SIM`) & sampling (`REAL SAMPLING · T 1.0 · P 0.95 · K 20`) pills → **(5)** chart body with direct labels + key delta pill → **(6)** reproducible footer (model, quant, tool, scope caveats). For any compression/offload visual, frame **What You Win vs What You Lose** side-by-side and anchor KL charts with a rejected negative control (`manifold_2b — NC2 REJECTED`).

## 3. Five mandatory truth & visual inspection gates (HARD RULES)

1. **Zero `--greedy` speed headlines:** `--greedy` (`temp=0`) is strictly for `ndiff = 0`. Every `tok/s` chart/post must use real model-card sampling and print the sampling tuple on the graphic.
2. **Full-context scaling curves:** plot prefill + **both speculative and serial** decode across `4K → 16K → 32K → 64K → 128K → 256K / 512K+` (never `0K`/`8K` cherry-picks).
3. **Honest hardware provenance:** visually and textually separate `NATIVE SILICON` (emerald) from `VRAM-CAP SIM ON B70` (amber); credit community native receipts by version and `#issue`/`PR`.
4. **Honest `Shipped` vs `Coming Next` boundaries:** tag offline contracts/trainers (e.g. `XeDraft` `CONTRACT + TRAINER`) with amber pills — never imply unshipped serving support.
5. **100% visual inspection before commit/post:** inspect every `.png` at full resolution and key frames (`start/mid/peak/end`) of every `.mp4`/`.gif` (zero text overlaps, clipping, missing glyphs, black quadrants, or privacy leaks under `audit_static.py`).

## 4. Standard 6-asset release kit & plain-text copy rules

1. **Social Hero Card** (`docs/assets/xe-serve-social-card.png`, `1280×640`) · 2. **Full Context Curve** (`1440×820`) · 3. **Quality vs Memory Trade-Off** (`1440×800`) · 4. **Release Before/After** (`1440×800`) · 5. **Card-Tier / Multi-GPU Overview** (`1440×800`) · 6. **Animated Latency Explainer** (`1280×720` `30 fps` `.mp4`).

- **Social copy rule (HARD RULE):** X/Twitter and Discord posts MUST be **100% plain text with ZERO Markdown** (no `**bold**`, `` `backticks` ``, `#`, or decimal walls — let the attached 2× charts carry the tables). Keep raw HTML/frames/drafts in gitignored scratch; commit only verified `docs/assets/*` and pass `audit_static.py` + `sync_xpu_skill.sh --check`.
