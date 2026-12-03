# B20 trajectory figure QA

All eight figures were generated with the `nature-figure` Python workflow at
88.9 mm width.

- Source validation: PASS, 21 checks, 0 warnings, 0 failures.
- Rendered PDF glyph floor: minimum 5.35 pt for all eight PDFs; no glyph below
  5 pt.
- Rendered collision audit: PASS for all eight PDFs; 0 failures and 0 warnings.
- Panel-alignment gate: `NOT APPLICABLE` for every figure because each exported
  figure contains one scientific panel. The recorded layout files are retained.
- Visual inspection: all eight final PNG/PDF/SVG/TIFF sets checked at final
  size; legends are inside the upper-left of the figure, use a light
  semi-transparent frame, and do not overlap trajectory strokes.

The collision reports are stored beside this file as
`*.collision-audit.json`. The single-panel layout records are stored as
`*.alignment-layout.json`.
