# README banner: spec for v2

Build an animated SVG banner for the top of `README.md`, under the `# Semi-DCSS` heading. It should look like a carefully made scientific figure, not a generic card. v1 is `docs/assets/semi-dcss-banner.svg`. It is replaced by this spec.

## Hard constraints

- SMIL animation only. No JavaScript, no external files or fonts (an SVG inside `<img>` can't load web fonts).
- Font stack: `-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif`.
- GitHub page colours: light `#ffffff`, dark `#0d1117`.
- Include `role="img"`, `<title>Semi-DCSS</title>` and a `<desc>` that describes the animation.

## Files

Write them from one Python 3 stdlib generator (seeded random) into `docs/assets/`:

| File | What |
|---|---|
| `banner-light.svg` | animated, light theme |
| `banner-dark.svg` | animated, dark theme |
| `banner-light-static.svg` | same with every `<animate>` removed (reduced motion) |
| `banner-dark-static.svg` | same, dark |

- The base attribute values are the **clustered end state**, so a static file is the animated one with the animations stripped and everything visible.
- No background rect. Transparent.
- Aim for under ~60 KB per animated file.

README markup:

```html
<picture>
  <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="docs/assets/banner-dark-static.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/banner-light-static.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
  <img src="docs/assets/banner-light.svg" width="100%" alt="Animation: scattered points get must-link and cannot-link constraints, then training pulls must-links together, pushes cannot-links apart and forms three clusters">
</picture>
```

## Palette (light / dark)

| Role | Light | Dark |
|---|---|---|
| Page colour (2 px ring around every point) | `#ffffff` | `#0d1117` |
| Ink: constraint lines, centre rings, rings on constrained points | `#191919` | `#efefef` |
| Label text | `#666666` | `#9c9c9c` |
| Unassigned points (grey) | `#ababab` | `#666666` |
| Cluster A (left) | `#257de0` | `#338ced` |
| Cluster B (middle) | `#f47230` | `#e76624` |
| Cluster C (right) | `#00b894` | `#00a888` |

- The cluster hues are the dataviz skill's validated first three categorical slots; they pass the all-pairs colour-blind checks.
- Orange and aqua are under 3:1 on white, so position identifies the clusters and colour only repeats it.
- No other hues. Text is never in a cluster colour.

## Type

System stack, 13 px, weight 400, lowercase. No other sizes.

## Layout

- `viewBox="0 0 900 220"`, plus `width="900" height="220"`.
- The scatter uses the full width: x 40–860, y 20–200.
- Final centres: A (200, 125), B (460, 85), C (710, 135). Centres stay at least 250 px apart.
- 16 points per cluster, Gaussian spread σ ≤ 22 px.
- Points: r 5 on light, r 4.5 on dark, with a 2 px stroke in the page colour.
- Scattered start positions cover the whole area and stay in bounds.

## Centres

- A hollow ring, r 7, 2 px **ink**, the whole time. It never changes to the cluster hue.
- Under it, a flat disc r 44 in the cluster hue: 12% opacity on light, 10% on dark.
- No dashes, no crosshair.
- Centres start 40–60 px off target and drift there during training.

## Constraints

- **Must-link:** two points of A that start about 350 px apart. Solid 2 px ink line.
- **Cannot-link:** one A point and one B point that start about 30 px apart. Dashed 2 px ink line (`stroke-dasharray="5 4"`).
- The four endpoint points are slightly larger, with a 2 px ink ring.
- Line endpoints use the same `values` / `keyTimes` / `keySplines` as their points, so they track exactly.

## Text: only these three labels

- `must-link` and `cannot-link`, 10 px above each line's midpoint, with `text-anchor="middle"`. They track the midpoint with the same timing.
- `centre`, once, 12 px to the right of A's centre ring. It tracks A's centre.
- All in the label colour.
- No title, tagline, legend, captions or cluster names.
- Labels must not collide with points or lines in any phase. Nudge the offset or pick another pair if they do.

## Motion: 12 s loop, `repeatCount="indefinite"`

| Time | What happens |
|---|---|
| 0–1.2 s | The scatter holds still (all grey) |
| 1.2–2.2 s | Centres, lines and labels fade in, staggered by 0.2 s |
| 2.2–7.0 s | Training: points and centres move to target with `keySplines="0.2 0.7 0.3 1"` (fast start, long settle). Each point has one intermediate keyframe with a ±10 px sideways offset, so the paths bend. Grey turns to the cluster hue only between 4.5 and 6.5 s |
| 7.0–10.8 s | Hold. At 8.5 s the lines drop to 40% opacity and the labels fade out |
| 10.8–11.4 s | Everything fades out. The reset happens while hidden |
| 11.4–12 s | The scatter fades back in |

Nothing pulses or wobbles. Use one shared `keyTimes` schedule where possible.

## Don't

1. Don't add a card, border, rounded corners, glow, title, tagline or legend.
2. Don't add colours beyond blue, orange, aqua and the greys. No red/green for the constraints, no text in a cluster colour.
3. Don't play the motion backwards, move everything on one linear tween, or show final colours or centre positions before training starts.

## How to check it

- Parse each SVG as XML.
- Render frames with headless Chrome:
  1. Make an HTML file that inlines the SVG several times.
  2. For each copy, run `svg.pauseAnimations(); svg.setCurrentTime(t)`.
  3. Screenshot it: `"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --disable-gpu --hide-scrollbars --window-size=W,H --virtual-time-budget=2000 --screenshot=out.png file://…`
- Render the light file on `#ffffff` and the dark file on `#0d1117`, at t = 0.6, 1.9, 4.0, 5.8 and 8.0 s, plus the static file.
- Look at the frames for collisions, clumping, bounds and contrast. Fix once.
- `node` is not installed on this Mac. The dataviz validator also has a Python version (`validate_palette.py`) in the skill's `scripts/` folder.
