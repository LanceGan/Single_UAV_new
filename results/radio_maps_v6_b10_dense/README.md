# Dense-scene B10 radio-map review pair

This directory contains a separate B10 review pair generated from
`configs/radio_map_v6_b10_dense.json`. It does not replace the active
`results/radio_maps_v6_b10` pair.

## Changed scene parameters

| Parameter | Value |
|---|---:|
| Building footprint fraction | `0.25` |
| Building density | `150 buildings/km²` |
| Building count | `600` |
| Building shape | non-overlapping square |
| Building side length | `40.8248 m` |
| Building height distribution | Rayleigh, scale `30 m` |
| Building height limits | `10–70 m` |
| Realized mean building height | `36.6098 m` |
| Building seed | `1` |

All other radio and sampling parameters match the B10 configuration.

## Validation summary

- Grid: `401 x 401`, resolution `5 m`, area `2000 x 2000 m`
- Explicit geometric LoS fraction: `0.2324239`
- G2A outage probability: min `0`, median `0.1773`, max `0.9996`
- G2A mean coverage probability: `0.7514682`
- A2G mean-power SNR: `10.1736–33.6136 dB`, median `26.4242 dB`
- Map validation: PASS
- Source validation: PASS, 21 checks
- Minimum rendered PDF font: `7.5 pt`
- PDF collision audit: `0 fail`, `0 warn` for both maps

## Files

- `RadioMap_G2A.npz`: validated G2A map
- `RadioMap_A2G.npz`: validated A2G map
- `RadioMap_G2A.{pdf,svg,png,tiff}`: G2A figure
- `RadioMap_A2G.{pdf,svg,png,tiff}`: A2G figure
- `*.alignment.json`: single-panel alignment applicability records
- `*.collision-audit.json`: final rendered collision reports

## Provenance

```text
G2A sha256 c5d2e97b6f34e6e286908a009cd23f46e0260a4d80f2d6ce10837f94ae9facdb
A2G sha256 869f8ac4a0cbe5df5914cf81cf708b8dbdecf9f1502889e6a304101c4b5bbe4c
config sha256 6c875179ea40fa79a11f68ec683d0b40e39d0eda02f9d5759246d30c30fde81a
geometry sha256 02d1ccb18f82e3e0f04a3853da0c97cc0fc64f74a5a1edd27720c6d508a06aeb
```
