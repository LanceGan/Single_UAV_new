# Payload protocol v9

> Historical protocol. Superseded by `PAYLOAD_PROTOCOL_V10.md`.

- Protocol: `paper-final-v9-b2-high1000-payloads`
- Bandwidth and radio maps: 2 MHz
- Medium and Low retain the v8 integer payloads.
- High is reduced by a further 10 MB at every inspection point.

| Level | Points 1–8 | Total |
|---|---|---:|
| Low | `[42,57,26,36,41,26,36,36]` | 300 MB |
| Medium | `[95,100,105,105,65,65,75,90]` | 700 MB |
| High | `[102,108,147,138,132,118,127,128]` | 1000 MB |
