# Action Spatial Smoke

Build and independently validate the local dataset using the project's `qwen_vl` Python:

```bash
python -m data_builder.action_spatial_smoke
python -m data_builder.validate_action_spatial_smoke
python -m unittest tests.test_action_spatial_smoke tests.test_spatial_smoke_geometry
python -m tools.action_spatial_smoke_viewer --port 8766
```

Open http://127.0.0.1:8766. The builder refuses to overwrite a nonempty output directory. Override `--source` and `--output` if necessary; validation accepts `--source` and `--dataset`.

The 30 train panoramas yield 30 shared states and 90 records. Each state has 1–10 observations, beginning with the initial frame and connected by executable moves. The numbered input EgoSphere uses the existing red current-center crosshair. Source panoramas and label overlays are offline only. A complete 480×240 geometric mask is stored for every candidate and history; gains use spherical cell areas. Coordinates refer to continuous edges of the 1920×960 EgoSphere, with the initial yaw at x=960, yaw increasing right and pitch increasing up. Normalized coordinates scale x and y to 0–1000, with x periodic. The discretized masks approximate view boundaries. Official APRS metadata does not verify scene groups across panorama files.
