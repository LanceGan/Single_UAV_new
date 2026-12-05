# Payload protocol v5

- Protocol: `paper-final-v5-independent-payloads`
- Low: unchanged from v3/v4
- Medium: independently redesigned heterogeneous profile
- High: restored to the previous v3 smooth profile

## Payload vectors

All values are MB per inspection point.

| Level | Points 1-8 | Total |
|---|---|---:|
| Low | `[60,75,45,55,60,45,55,55]` | 450 MB |
| Medium | `[200,180,60,80,90,190,50,50]` | 900 MB |
| High | `[165,170,210,200,195,180,190,190]` | 1500 MB |

Medium is intentionally not `2 * Low`; its dominant points are 1, 2, and 6.
High is intentionally smooth and does not share Medium's hotspot pattern.

## PRIGA orders with normalized equal weights

The active PRIGA objective is:

```text
flight / distance-TSP reference time
+ upload proxy / (total payload / 10 MB/s)
+ contiguous outage / 5 s
```

All three coefficients are 1:

| Level | DRM-HO / PRIGA order |
|---|---|
| Low | `[1,8,6,5,3,2,7,4]` |
| Medium | `[1,8,6,5,3,2,7,4]` |
| High | `[1,8,6,5,3,2,7,4]` |

## Generated order root

`journal_results/e5-official-v5-normalized-priga-v1/orders.json`

This payload change invalidates v4 result comparisons. Existing v4 results
remain provenance only and must not be mixed with v5 results.
