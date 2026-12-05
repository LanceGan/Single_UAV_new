# Payload protocol v8

> Historical protocol. Superseded by `PAYLOAD_PROTOCOL_V9.md`.

- Protocol: `paper-final-v8-b2-reduced-payloads`
- Bandwidth and radio maps: 2 MHz
- Total reductions from the preceding payload set:
  - Low: `18.75 MB × 8 = 150 MB`
  - Medium: `25 MB × 8 = 200 MB`
  - High: `52.5 MB × 8 = 420 MB`

| Level | Points 1–8 | Total |
|---|---|---:|
| Low | `[42,57,26,36,41,26,36,36]` | 300 MB |
| Medium | `[95,100,105,105,65,65,75,90]` | 700 MB |
| High | `[112,118,157,148,142,128,137,138]` | 1080 MB |

Integer adjustment preserves each reduced total exactly. High alternating `.5`
values are rounded down on odd points and up on even points. Low `.25` values
are rounded down except for points 1 and 2, where the deterministic
largest-remainder tie-break allocates the two required `+0.75` adjustments.
