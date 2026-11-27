# Court calibration: marking the key so shots land in the right place

Court mapping turns the shooter's feet at release into a point on the half-court map. It needs one thing from you: the **four corners of the painted key** (the lane) on one video frame. Everything else (finding shots, matching the shooter, tracking the floor) is automatic.

Most mapping problems are wrong corners, not code. This page shows a worked example on our practice court, how to check your corners before analysing, and what the map can and cannot place.

For the upload workflow itself see [app/uploads/README.md](../app/uploads/README.md); for live camera court mode see [app/live/README.md](../app/live/README.md).

---

## 1. Worked example: our covered practice court

Clip: `part_B_small.mp4`, the first 20 s of `part_B_scoring_114-180s.mp4` (1280 × 720, 30 fps, 3 shots). Setup frame: 0:00.

![Upload setup for the practice court: basket, shooting area, shooter and corners A-D on the yellow key](figures/court_calibration/upload_setup_example.jpg)

| Mark on frame | Native pixels (1280 × 720) | Format |
|---|---|---|
| **Visible paint corners A–B–C–D** | `175,503.5;919,528.5;887.5,470;438,454` | four `x,y` pairs, `;` between them |
| Active basket rectangle | `410,150,505,230` (hoop and net, small margin) | `left,top,right,bottom` |
| Shooting area rectangle | `60,30,1250,700` (must contain the basket box) | `left,top,right,bottom` |
| Shooter rectangle | `465,300,585,485` (the player at 0:00) | `left,top,right,bottom` |

To type values instead of drawing: pick the item in **Mark on frame** (the dropdown above the picture), open **Enter native-pixel coordinates instead of drawing** under the picture, paste, and click **Apply to selected marking**.

**Result** (27 November 2026, branch `feature/courtfix`): 3 shots found (made, missed, made), all matched to the shooter. Shots 1 and 2 were placed in the key just in front of the basket, where they were taken; shot 3 was withheld by a safety check (see [Troubleshooting](#6-troubleshooting)).

---

## 2. Which lines are the key

This court has three overlapping sets of markings (white, yellow and red). **The key that belongs to this basket is the yellow one.**

| Edge | On this court |
|---|---|
| **Baseline (A–D)** | The slanted **yellow** line just in front of the blue padding, under the backboard |
| **Near side (A–B)** | The yellow line along the bottom of the key, with small yellow lane-space ticks on it |
| **Free-throw line (B–C)** | The short slanted yellow line where the yellow half-circle starts, around the middle of the frame |
| **Far side (C–D)** | The faint line from the top of the free-throw line back to the baseline |

Click the corners **in order around the key**:

```
            (far side, away from the camera)
      D ●━━━━━━━━━━━━━━━━━━━━● C
        ┃                    ┃
 hoop → ┃     painted key    ┃ ← free-throw line (half-circle starts here)
        ┃                    ┃
      A ●━━━━━━━━━━━━━━━━━━━━● B
            (near side, closest to the camera)
   baseline                 free-throw line
```

- **A**: baseline corner nearest the camera.
- **B**: along the near side, away from the hoop, to the free-throw line.
- **C**: the other end of the free-throw line.
- **D**: back along the far side to the baseline, near the basket stand.

A and D are both near the hoop; B and C are both at the free-throw line. On screen the key is a slanted four-sided shape because of perspective, not a rectangle.

### Mistakes we made, and what they look like on the map

| Mistake | What the map shows |
|---|---|
| Using the **white** slanted line as the baseline | Every shot lands on the baseline, "behind the board". The shooter was standing on the line marked as baseline. |
| Corners around **half the court** (C and D at the image edge) | Locations squeezed towards the baseline or withheld |
| Clicking A → B **along the baseline** | Map turned 90°. A–D must be the baseline. |
| Corners at the very edge of the picture | Rejected: corners must be visible inside the image |

---

## 3. Check before you analyse

Click **Preview paint calibration**. A **white dashed grid** (4 × 4) is drawn through A–D; its outer edges should sit on the painted lines of the key. If it is twisted or off the paint, re-mark the corners and preview again. Then tick **I confirm these four visible paint corners** and click **Analyse video**.

A stronger check is to project the court's standard markings from your four corners and see whether they land on the paint. For the example above, the free-throw circle (magenta) falls exactly on the painted yellow half-circle:

![Key (green) drawn from corners A-D, with the projected free-throw circle (magenta) on the painted one and a FIBA three-point arc (cyan)](figures/court_calibration/corner_check_overlay.jpg)

The cyan FIBA three-point arc is close but not exact: this court's arc was not painted to FIBA size. It is not used for mapping.

---

## 4. What the map can place

The four corners define a mapping for the whole floor, but positions are only trusted near the key. Distances are in "key units" (1 = the key's width or length, about 4.9 m × 5.8 m on a FIBA court):

| Shooter's feet | Result |
|---|---|
| Inside the key | **Mapped** |
| Up to 0.45 key-widths either side (≈ 2.2 m), and up to 1.8 key-lengths from the baseline (≈ 10 m, past the top of the arc) | **Mapped**, flagged "outside paint support" |
| Further out: wide wings, corners | **Withheld** ("outside local support") |

![Mapped zone (green) for the example corners; the key is outlined in yellow](figures/court_calibration/mapped_zone.jpg)

Why the limit: the four corners are only about 5 m apart, so a few pixels of click error grow into metres at the corner three. Withheld shots still count in the totals, shot library and made/missed results. The limit is set in `courtvision/backend/processor.py` (`map_player`).

---

## 5. Other videos and the live camera

- **Different resolution, same camera position**: corner pixels scale with the frame. For a 1920 × 1080 copy of the same view multiply every number by 1.5; for 3840 × 2160 by 3.
- **Different camera position**: mark the corners again on that video's setup frame.
- **Setup frame**: shooter matching and court mapping start from the frame you mark on, so pick one near the start of the clip.
- **The shooter leaving the frame.** In uploaded videos the shooter is re-selected automatically when exactly one person with the same shirt colour comes back; if two people match, or the shirt differs, later shots get no shooter and no location. Keep other players in different colours, or keep the shooter in view.
- **Keep the camera fixed.** The floor tracker follows small movements; if it loses the paint, later locations are withheld until you recalibrate.
- **Live camera / cloud**: the same corners and checks apply. On the free cloud CPU (~2 processed frames per second) calibration now holds; before the fix it was dropped on the first frame (see [app/live/README.md](../app/live/README.md#court-calibration-and-shot-finding-fixes-27-november-2026)).

---

## 6. Troubleshooting

Each shot's reason is shown under **Selected shot location** on the Court map.

| Message | Meaning | What to do |
|---|---|---|
| Dots behind the board / on the baseline | Corners on the wrong lines | Re-mark using section 2; check the preview grid |
| *Location withheld · outside local support* | Feet outside the mapped zone (section 4) | Expected for wings and corners |
| *No stable, visible ground-contact block near release* | Feet moving, hidden, or not clearly at the bottom of the player box just before release | Usually a jump or step into the shot; nothing to fix |
| *Court identity is ambiguous at release* | Two overlapping people around the release (a brief one- or two-frame glitch is now tolerated) | Keep other players clear of the shooter |
| *Shooter release is not reliably matched* / *No selected person with usable release evidence* | No tracked shooter at that shot: they left the frame and were not re-selected (another person with the same shirt colour, or never fully back in view) | Keep the shooter in view, or split the video and select the shooter again |
| *Competing ball detections make the release chain ambiguous* | More than one ball near the shooter's hands | Keep spare balls out of view |
| *No valid court calibration at release* | Floor tracking was lost before the shot | Keep the camera fixed; recalibrate |
| Only some shots found | Shot finding, not calibration | See the fixes in [app/live/README.md](../app/live/README.md#court-calibration-and-shot-finding-fixes-27-november-2026) |
