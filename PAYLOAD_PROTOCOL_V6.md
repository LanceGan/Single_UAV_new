# Payload protocol v6

> Historical protocol. Superseded by `PAYLOAD_PROTOCOL_V8.md`; v6 payloads
> must not be mixed with v8 results.

- Protocol: `paper-final-v6-balanced-payloads`
- Low and High: unchanged from v5
- Medium: balanced six-to-eight-point interpolation

## Payload vectors

| Level | Points 1-8 | Total |
|---|---|---:|
| Low | `[60,75,45,55,60,45,55,55]` | 450 MB |
| Medium | `[120,125,130,130,90,90,100,115]` | 900 MB |
| High | `[165,170,210,200,195,180,190,190]` | 1500 MB |

The six-value manuscript profile `[160,170,180,110,130,150]` was linearly
interpolated onto eight equally spaced positions:

```text
[120.143, 125.507, 130.870, 127.652, 90.107, 91.180, 101.907, 112.634]
```

The interpolated vector was then rescaled to preserve the 900 MB total and
rounded to the nearest 5 MB. The final vector remains exactly 900 MB. All eight
Medium values lie between the corresponding Low and High values.

## Status

The final normalized PRIGA orders are generated under:

```text
journal_results/e5-official-v6-balanced-payloads-v1/orders.json
```
