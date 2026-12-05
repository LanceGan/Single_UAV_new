# 2 MHz radio-map protocol v1

- Protocol version: `paper-final-v7-b2-balanced-payloads`
- Uplink/downlink bandwidth: 2 MHz
- G2A noise: `-101.9897 dBm` (NF 9 dB)
- A2G noise: `-105.9897 dBm` (NF 5 dB)
- Map directory: `results/radio_maps_v6_b2_dense`
- Radio-map configuration: `configs/radio_map_v6_b2_dense.json`

The bandwidth reduction lowers thermal noise by `10 log10(10/2) = 6.9897 dB`.
The map generator therefore recomputes G2A coverage/outage and A2G mean-power
SNR with the 2 MHz noise bandwidth; it does not rescale the 10 MHz map by 0.2.

The G2A/A2G map figures were regenerated with the Python `nature-figure`
workflow. Both PDFs pass the 5 pt glyph audit and the rendered collision audit.
