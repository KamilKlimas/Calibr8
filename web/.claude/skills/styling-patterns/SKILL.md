---
name: styling-patterns
description: Use when adding or changing CSS in web/ (new styles, a new component's stylesheet, moving rules between files). Where a rule goes, the cascade layer order, and how to keep the cascade predictable.
---

# Styling patterns

Plain CSS, no CSS Modules, no Tailwind, no new dependencies. Vite bundles every imported stylesheet into one file, so the split below exists for people, not for performance.

## Where a rule goes

| The rule styles | File | Layer |
|---|---|---|
| a design token (color, type scale, spacing) | `src/styles/tokens.css` | `tokens` |
| a `@font-face` | `src/styles/fonts.css` | none |
| an element (`body`, `h1`, `button`, `input`), focus, reduced motion | `src/styles/base.css` | `base` |
| a shape shared by several components (slanted controls, `.toggle-group`, the cut-corner frame) | `src/styles/shapes.css` | `shapes` |
| page structure (`.app`, `.report`, the `.round-detail` grid) | `src/styles/layout.css` | `layout` |
| a class used by more than one component | a file in `src/styles/`, imported in `src/index.css` | `components` |
| a class used by one component | `Component.css` next to `Component.tsx`, imported by it | `components` |

Wrap a file's rules in its layer: `@layer components { … }`. Never write a rule outside a layer: unlayered rules beat every layer and break the order below.

## Layer order

- The order is declared once, as the first line of `src/index.css`: `@layer tokens, base, shapes, layout, components;`. A later layer beats an earlier one regardless of specificity or import order.
- The first appearance of a layer name fixes its position. `src/main.tsx` imports `./index.css` before `App`, so the declaration comes first. Keep that import first.
- A new layer goes into that one declaration and nowhere else.
- `!important` reverses the order: an important rule in an earlier layer beats one in a later layer. The only `!important` is the reduced-motion reset in `base`; do not add more.

## Inside a layer

- Colors, spacing, type and radii come from tokens (`var(--…)`), never literal values.
- Keep selectors flat (one class, or a class and an element). Within one layer, equal specificity is decided by source order, which is fragile across files.
- A new slanted control joins the selector list in `shapes.css`; it does not copy the clip-path rules.
- State is read from attributes (`aria-pressed`, `disabled`, `role`), not from extra classes.

## Done

`npm run lint` and `npm run build` pass, as in `web/AGENTS.md`. A change that only moves CSS must leave the rendered page identical: compare screenshots before and after.
