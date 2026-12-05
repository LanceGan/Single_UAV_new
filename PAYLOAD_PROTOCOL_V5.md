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

## PRIGA orders

The regenerated v5 orders are:

| Level | DRM-HO / PRIGA order |
|---|---|
| Low | `[1,8,6,5,2,7,3,4]` |
| Medium | `[2,7,3,5,4,1,6,8]` |
| High | `[1,8,6,5,3,2,7,4]` |

All three DRM-HO orders are distinct.

## Generated order root

`journal_results/e5-official-v5-independent-payloads-v3/orders.json`

This payload change invalidates v4 result comparisons. Existing v4 results
remain provenance only and must not be mixed with v5 results.
