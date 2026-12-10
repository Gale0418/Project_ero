---
name: Project Ero
description: MiniMax H3 本地導演台的 camcorder viewfinder director deck。
colors:
  ink: "#f1f2e9"
  ink-soft: "#b9c1bb"
  ink-dim: "#79827e"
  ground: "#070b0d"
  ground-deep: "#030607"
  panel: "#0d1315"
  panel-raised: "#131b1d"
  line: "#273235"
  line-strong: "#495659"
  amber: "#ffb548"
  amber-soft: "#d99535"
  cyan: "#79e7dc"
  error: "#ff6f6f"
  primary-hover: "#ffc66e"
typography:
  display:
    fontFamily: "Ero Rajdhani, Bahnschrift Condensed, Aptos Display, sans-serif"
    fontSize: "clamp(20px, 2vw, 29px)"
    fontWeight: 650
    lineHeight: 1
    letterSpacing: "-0.02em"
  headline:
    fontFamily: "Ero Rajdhani, Bahnschrift Condensed, Aptos Display, sans-serif"
    fontSize: "16px"
    fontWeight: 650
    lineHeight: 1.1
    letterSpacing: "0.03em"
  body:
    fontFamily: "Segoe UI, Microsoft JhengHei UI, sans-serif"
    fontSize: "12px"
    fontWeight: 400
    lineHeight: 1.5
  label:
    fontFamily: "Cascadia Mono, JetBrains Mono, Consolas, monospace"
    fontSize: "8px"
    fontWeight: 600
    lineHeight: 1
    letterSpacing: "0.08em"
  data:
    fontFamily: "Cascadia Mono, JetBrains Mono, Consolas, monospace"
    fontSize: "10px"
    fontWeight: 500
    lineHeight: 1
    letterSpacing: "0.06em"
rounded:
  none: "0px"
spacing:
  xs: "4px"
  sm: "8px"
  md: "12px"
  lg: "16px"
  xl: "20px"
  2xl: "24px"
components:
  button-primary:
    backgroundColor: "{colors.amber}"
    textColor: "#1b1206"
    rounded: "{rounded.none}"
    padding: "0 14px"
    height: "46px"
  button-primary-hover:
    backgroundColor: "{colors.primary-hover}"
    textColor: "#1b1206"
    rounded: "{rounded.none}"
  button-transport:
    backgroundColor: "transparent"
    textColor: "{colors.ink-soft}"
    rounded: "{rounded.none}"
    padding: "11px"
    size: "42px"
  input-field:
    backgroundColor: "#080d0f"
    textColor: "{colors.ink}"
    rounded: "{rounded.none}"
    padding: "7px 9px"
    height: "38px"
  source-drop:
    backgroundColor: "#0d1416"
    textColor: "{colors.ink-soft}"
    rounded: "{rounded.none}"
    padding: "10px 12px"
    height: "62px"
  shell-badge:
    backgroundColor: "transparent"
    textColor: "{colors.amber}"
    rounded: "{rounded.none}"
    padding: "4px 6px"

# Design System: Project Ero

## Overview

**Creative North Star: "Camcorder Viewfinder Director Deck"**

Project Ero is a local MiniMax H3 director console, not a generic SaaS card wall. The visual world treats the screen as a black camcorder viewfinder: cream OSD text sits over a real 16:9 evidence frame, amber marks warnings and the next decisive action, and cool cyan confirms local readiness or a completed signal. The density is instrument-like and scan-efficient, with a small amount of OWO+ personality kept subordinate to readable controls.

The direction contract is grounded list #4, seed `03cf0e9c`. Its durable anchors are the 64px instrument rail, the 72px command bar, the central C2 interface-preview frame, the 360px director-control bay, safe-frame corners, focus brackets, timecode/data labels, and the fixed lower action dock. The shell is honest: H3 is visibly `SHELL ONLY` / `WAITING BACKEND` until a real local connection exists, while Image Lab remains a separate preserved workspace.

**Key Characteristics:**

- Black camera body surfaces with cream OSD typography and crisp one-pixel separators.
- Amber caution/action signal and cyan confirmation/local signal; color never carries state alone.
- Square instrument geometry, safe-frame brackets, zebra warning, timecode, and provenance readouts.
- High-density scanning without sacrificing Traditional Chinese copy, focus visibility, or reduced-motion support.

## Colors

The palette is a near-black camera body with warm amber controls, cool cyan confirmation, and quiet green-gray text ramps. Surfaces are layered tonally instead of relying on decorative color fields.

### Primary

- **Viewfinder Amber**: The primary action, caution, active stage, recording marker, and resource threshold signal. Keep it scarce enough that the next decision is obvious.
- **Primary Hover Amber**: A brighter response for an already-amber action; it is not a second semantic state.

### Secondary

- **Local Cyan**: Confirmation, playback readiness, local-mode indicator, and healthy operational pulse. It must not imply that an H3 backend is connected.

### Tertiary

- **Error Coral**: Offline, failed, and hard-stop/error states. Pair it with explicit text explaining the condition.

### Neutral

- **Instrument Ink**: Primary readable text and OSD content.
- **Soft Ink**: Supporting labels, controls, and timecode.
- **Dim Ink**: Metadata, hints, disabled affordances, and secondary captions.
- **Ground / Deep Ground**: Page and scrollbar backgrounds.
- **Panel / Raised Panel**: Director bays, legacy surfaces, and lifted control groups.
- **Line / Strong Line**: Structural separators, field borders, safe-frame guides, and interactive hover boundaries.

**The Two-Signal Rule.** Amber means attention or an action to take; cyan means confirmation or local readiness. Never use either color as a substitute for a status label.

## Typography

**Display Font:** Local OFL Rajdhani (`Rajdhani-SemiBold.ttf`, exposed as `Ero Rajdhani`) with `Bahnschrift Condensed`, `Aptos Display`, and `sans-serif` fallbacks.
**Body Font:** `Segoe UI` with `Microsoft JhengHei UI` and `sans-serif` fallbacks.
**Label/Mono Font:** `Cascadia Mono` with `JetBrains Mono`, `Consolas`, and `monospace` fallbacks.

**Character:** Rajdhani gives the console a compact instrument face; Segoe UI keeps Traditional Chinese instructions comfortable for long sessions; the mono face makes seeds, frame counts, model facts, and provenance read as measured data.

### Hierarchy

- **Display** (650, `clamp(20px, 2vw, 29px)`, line-height 1): Command-bar title and major workspace identity.
- **Headline** (650, `16px`, line-height 1.1): Scene name, director settings, Image Lab headings, and queue headings.
- **Title / control label** (600, `10–12px`, roughly 1.3–1.5): Field labels, stage names, and short action copy.
- **Body** (400, `12px`, line-height 1.5–1.65): Instructions, prompt text, captions, and Traditional Chinese explanation.
- **Label / data** (500–700, `8–11px`, line-height 1, letter spacing `.05–.14em`, often uppercase): OSD, status badges, seeds, model facts, timecode, and operational counters.

**The Data Is Measured Rule.** Use the mono face and tabular-looking spacing for values that must be compared or copied; do not turn explanatory Chinese prose into all-caps telemetry.

## Layout

The desktop shell is a two-column instrument: a fixed 64px rail and a fluid workspace. The workspace has a 72px command bar, then the H3 panel split into a flexible monitor deck and a 360px director-control bay. The monitor deck uses 20px top / 24px side / 16px bottom padding and keeps the evidence frame as the visual center. The viewfinder is a real 16:9 presentation of the C2 interface preview, with the transport row beneath it, a three-stage lens track below that, and a truth line before the lower 58px operations strip.

At widths up to 1100px the director bay moves below the monitor and its controls use a two-column scan grid; page overflow becomes available for the taller single-column flow. At widths up to 720px the rail becomes a fixed 58px bottom navigation, the command bar becomes 62px tall, the viewfinder retains a 16:9 ratio, metadata is reduced, and the control form returns to one column. The operations strip collapses to one visible row, and the toast stays above the bottom navigation. Preserve the order: evidence frame → stage/provenance → director controls → primary action.

## Elevation & Depth

Depth is mostly tonal and structural: dark panels, one-pixel separators, and a few raised control surfaces establish the camera-body hierarchy. Shadows are reserved for the evidence frame, fixed action dock, and transient shell toast; cards and fields do not float like a marketing dashboard. Motion is short and instrumental: panel entry, focus-bracket response, state pulse, and toast reveal. Honor `prefers-reduced-motion` by reducing animations and transitions to near-zero.

### Shadow Vocabulary

- **Viewfinder ambient** (`0 18px 42px rgba(0,0,0,.38)`): Separates the evidence image from the monitor deck.
- **Action dock lift** (`0 -14px 24px rgba(3,6,7,.72)`): Keeps the fixed primary action legible above the control bay.
- **Toast lift** (`0 12px 32px rgba(0,0,0,.38)`): Marks a transient shell message without changing page hierarchy.

**The Instrument, Not the Dashboard Rule.** Use tonal layering and rules first; a shadow must explain an overlay or physical separation, never decorate a generic card.

## Shapes

The system is deliberately square: controls, fields, panels, chips, transport rows, and legacy cards use a `0px` radius. Geometry comes from hard edges, one-pixel lines, dashed source-drop boundaries, clipped primary-action corners, and the four-corner safe frame. Focus brackets and OSD markers are camera syntax, not ornamental decoration. Do not introduce rounded SaaS cards or soft pill controls into the director deck.

## Components

### Instrument Rail & Navigation

- **Shape:** 64px vertical rail with square buttons, a 2px amber active edge, and a separated local-mode footer.
- **States:** Active H3 is amber on a slightly lifted dark surface; hover raises text contrast; unavailable areas are visibly dimmed and announce their shell message.
- **Responsive:** On mobile, only available primary workspaces remain in a 58px fixed bottom rail; active state moves to a 2px top edge.

### Viewfinder & OSD

- **Role:** The central evidence surface always shows the C2 interface preview as an interface preview, never as a claim of a connected H3 run.
- **Structure:** Real video/poster, shade overlay, safe-frame corners, focus brackets, OSD corners, zebra warning, and centered frame counter.
- **Vocabulary:** `INTERFACE PREVIEW`, H3 family, native resolution, FPS/frame count, seed, Spectrum settings, steps, and RAM cut stay visible as instrument readouts.

### Lens Track & Transport

- **Shape:** Square transport controls with a 2px amber active-stage underline and thin connecting ticks.
- **States:** Playback is controlled by explicit play/pause and mute buttons; stage selection uses `aria-pressed` and a visible active underline.

### Director Controls & Fields

- **Style:** Dark inset fields with one-pixel line borders, zero radius, amber caret/focus, and compact 8px mono section labels.
- **Source drop:** Dashed boundary and amber icon signal an input affordance, while its shell message states that Image-to-Video is not yet wired.
- **Primary action:** The amber `QUEUE H3 DRAFT` action uses clipped corners to echo a camera control plate; its note and resource gate remain explicit about backend readiness.

### Status & Truth Surfaces

- **Status:** `SHELL ONLY`, `WAITING BACKEND`, `未接線預覽`, `LOCAL`, `PLAYBACK READY`, and `介面預覽` are product truth, not placeholder decoration.
- **Accessibility:** Keep the existing semantic tabs, tabpanels, labels, live status region, button names, `aria-pressed`, `aria-disabled`, and 2px amber `:focus-visible` outline with 3px offset. Errors, warnings, offline state, and resource stops must have text as well as a color.

### Next Wiring Contract

When the next milestone connects the local H3 backend, preserve this visual and product truth: MiniMax H3 remains the only video model family; Wan/LTX or a cloud/API fallback must never masquerade as preview or final. Replace `SHELL ONLY` / `WAITING BACKEND` only with measured local state, keep 608×352 C2 and C1 native 608×352 as explicit provenance-bearing options, enforce the `< 1.0 GB` hard-stop gate, and retain prompt snapshot, seed, workflow, manifest, logs, and approval history. Unknown and not-yet-measured states stay labeled until evidence exists.

## Do's and Don'ts

### Do:

- **Do** keep the camcorder viewfinder grammar visible: safe-frame corners, focus brackets, OSD readouts, timecode, and stage progression.
- **Do** use the existing local OFL Rajdhani file for display text and preserve the body/data fallback stacks.
- **Do** keep square geometry, thin separators, dark tonal layers, and amber/cyan semantics consistent across H3 and the preserved Image Lab.
- **Do** make status legible in text, keyboard reachable, focus-visible, and reduced-motion safe.
- **Do** label demo media and provisional evidence as interface preview; preserve provenance rather than implying a backend result.

### Don't:

- **Don't** replace this deck with a generic rounded SaaS card wall, pastel dashboard, or decorative neon treatment.
- **Don't** use Wan, LTX, cloud services, MiniMax API, or another proxy model to imply H3 preview/final behavior.
- **Don't** claim H3 backend, resource monitoring, Image-to-Video, library, runs, or settings are connected while their shell messages say otherwise.
- **Don't** make amber, cyan, red, zebra stripes, or motion the sole carrier of state; pair every meaningful state with text and controls that work without motion.
- **Don't** overwrite approved versions or erase prompt/seed/workflow/provenance when wiring future generation stages.
