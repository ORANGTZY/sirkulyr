# Sirkulyr Design System Specification

## 1. Product Identity & Design Read

- **Product:** Sirkulyr (GPU Rack Liquid-Cooling & Thermal-Throttling Operations Console)
- **Primary Operators:** AI data center NOC engineers, facility cooling technicians, and SRE on-call responders diagnosing Coolant Distribution Unit (CDU) anomalies under time pressure.
- **Design Read:** High-density industrial observability instrument inspired by facility SCADA/DCIM telemetry panels, Grafana operational boards, and disciplined engineering tools. The interface prioritizes rapid fault triage, unambiguous unit legibility, and calm visual authority over marketing theatrics.
- **Identity Motif:** Left-edge 3px semantic status rail + monospace `tabular-nums` sensor strip pairing every physical measurement with its explicit SI/engineering unit (`°C`, `kPa`, `L/min`, `mm/s`, `kW`, `ms`).

## 2. Liveliness Dials

- **Dial Configuration:** `ENERGY 1 / RHYTHM 2 / MOTION 1`
- **ENERGY 1 (Calm Operational Authority):** Neutral dark charcoal surfaces keep visual noise near zero so semantic fault states (`WARNING`, `CRITICAL`, `EMERGENCY`) command immediate attention without competing against decorative background glows.
- **RHYTHM 2 (Functional Density Variation):** Dense compact KPI strips and tabular alert logs alternate with spacious asymmetric diagnostic workspaces (2-column simulator/inference split and full-width statistical drift plots).
- **MOTION 1 (Purposeful State Feedback Only):** Transitions are restricted to 120ms focus/hover state changes, active request spinners, and optional 4-second telemetry polling that respects `prefers-reduced-motion: reduce`.

## 3. Color Tokens & WCAG AA Contrast Ratios

Dark surfaces are solid and opaque (no radial neon background orbs, no multi-layer glassmorphism, no colored drop-shadow glows).

| Token | Hex | Role | Contrast vs `#0b0f14` / `#11161d` |
|---|---|---|---|
| `--bg-canvas` | `#0b0f14` | Root viewport canvas | Base surface |
| `--bg-panel` | `#11161d` | Primary operational panel surface | Elevation +1 (1px border separation) |
| `--bg-control` | `#161d26` | Inputs, selects, inactive tabs, table header | Elevation +2 |
| `--bg-elevated` | `#1c2530` | Modal dialog & active row hover | Elevation +3 |
| `--border-subtle` | `#232e3c` | Structural 1px panel & divider hairlines | Non-text container boundary |
| `--border-strong` | `#334155` | Interactive control border (`>= 3.0:1` UI component contrast) | `3.1:1` |
| `--text-primary` | `#f1f5f9` | Primary headings, active values, table values | `15.4:1` (AAA) |
| `--text-secondary` | `#94a3b8` | Field labels, axis ticks, metadata, timestamps | `6.4:1` (AA normal text) |
| `--text-code` | `#cbd5e1` | Monospace telemetry strips & SOP excerpts | `10.8:1` (AAA) |
| `--accent-primary` | `#22d3ee` | Active tab indicator, focus ring, primary action highlight | `10.5:1` on dark; `#06b6d4` fill uses `#041318` dark text (`8.7:1`) |
| `--status-ok` | `#34d399` | Healthy / stable / grounded (`OK`, `NORMAL`) | `9.8:1` text on `#06281e` tinted fill |
| `--status-warn` | `#fbbf24` | Advisory / early thermal or PSI drift (`WARNING`, `ADVISORY`) | `11.2:1` text on `#2a1c05` tinted fill |
| `--status-crit` | `#f87171` | Hard-rule breach, throttle risk, leak, injection block (`CRITICAL`, `EMERGENCY`) | `7.1:1` text on `#2c0b0e` tinted fill |

## 4. Typography & Numeric Discipline

- **UI & Headings Font (`--font-sans`):** `Inter`, `-apple-system`, `BlinkMacSystemFont`, `"Segoe UI"`, `sans-serif`.
  - Application title (`h1`): `16px` (`1rem`), weight `600`, tight tracking (`-0.01em`).
  - Workspace panel title (`h2`): `15px` (`0.9375rem`), weight `600`, sentence case (never wide-tracked uppercase monospace).
  - Sub-panel & chart title (`h3`): `13px` (`0.8125rem`), weight `600`, sentence case.
  - Field & axis labels: `12px` (`0.75rem`), weight `500`, `--text-secondary`.
- **Telemetry & Code Font (`--font-mono`):** `"JetBrains Mono"`, `"Fira Code"`, `ui-monospace`, `Consolas`, `monospace`.
  - Mandatory `font-variant-numeric: tabular-nums` (`tabular-nums`) on every live sensor value, slider readout, probability, MSE score, latency (`ms`), request counter, timestamp, and table metric cell so digits never shift horizontally during updates.

## 5. Layout, Surface & Component Discipline

- **Single-Border Container Rule:** Each logical panel uses one `1px solid var(--border-subtle)` boundary with `8px` (`rounded-lg`) radius; controls use `6px` (`rounded-md`) radius; inline status tags use `4px` (`rounded`) radius. Inner KPI readouts separate via `1px` internal hairlines (`divide-y` / `divide-x` or borderless definition cells) rather than triple-nested bordered cards.
- **Navigation Tab Bar:** Horizontal `role="tablist"` console bar with crisp bottom/left active accent indicator rather than oversized marketing feature cards.
- **Zero Placebo Controls:** Every button, preset selector, slider, checkbox, and modal action triggers a real API request or deterministic state update.
- **Chart Discipline (Recharts):**
  - Every chart includes explicit axis labels and physical/statistical units (`SHAP log-odds impact`, `Population Stability Index (PSI)`, `Sample window step`, `CUSUM statistic (sigma)`).
  - Responsive mobile margins and compact `YAxis` widths (`110px` on `<640px`, `148px` on `>=640px`) prevent plot area collapse on `360px` viewports.
  - Every data view implements explicit loading, empty, and error states.
- **Accessibility & Mobile Floor:**
  - Single document `<h1>` with sequential `<h2>` and `<h3>` hierarchy, `<header>`, `<main>`, and `<footer>` landmarks.
  - Minimum `44px x 44px` (`min-h-11 min-w-11`) touch target size on interactive controls across mobile/tablet breakpoints.
  - Visible `<label htmlFor>` on every form input, select, and textarea; modal dialogs support `role="dialog"`, `aria-modal="true"`, `aria-labelledby`, and `Escape` dismissal; high-contrast `2px` cyan `focus-visible` ring on all focusable elements.

## 6. One-Line Design Rationales (R-31)

- **Dark Palette (`#0b0f14` / `#11161d`):** Reduces eye strain on 24/7 NOC wallboards while maximizing contrast for amber/red thermal fault indicators (`R-21`).
- **Single Cyan Functional Accent (`#22d3ee`):** Separates interactive operator controls and focus state from semantic green/amber/red equipment health signals (`R-29`).
- **Sans Headings + Tabular Monospace Data:** Keeps prose scannable without fake-terminal clichés while preventing numeric column jitter during live telemetry polling (`R-06`).
- **Asymmetric 5/7 Simulator Grid + Compact Data Strips:** Gives charts and SOP mitigation steps primary horizontal width while keeping 11 sensor sliders reachable above the fold (`R-05`).
- **Tighter `4px-8px` Corner Radii + Hairline Dividers:** Reinforces industrial hardware instrumentation character and removes nested card clutter (`R-11`).
- **Domain-Specific Technical Icons Only:** Uses functional status/subsystem glyphs (`Gauge`, `BookOpenCheck`, `Activity`, `TrendingUp`, `ShieldAlert`) with `aria-hidden="true"` and zero decorative AI sparkles or button arrows (`R-04`, `R-08`).
