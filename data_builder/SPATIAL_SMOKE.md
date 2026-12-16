# APRS spatial smoke data

Build from the official APRS Train panorama manifest (read-only). The output directory must be empty. It is local data and is excluded from Git.

```bash
/home/xiaofeng/miniconda3/envs/qwen_vl/bin/python -m data_builder.spatial_smoke \
  --source /home/xiaofeng/datasets/APRS/APRS_dataset \
  --output datasets/APRS_Spatial_Smoke_v1 --seed 42 \
  --memory-count 20 --localization-count 20 --source-count 20 \
  --min-steps 1 --max-steps 15 --split train --visualization
/home/xiaofeng/miniconda3/envs/qwen_vl/bin/python -m data_builder.validate_spatial_smoke
/home/xiaofeng/miniconda3/envs/qwen_vl/bin/python -m tools.spatial_smoke_viewer --port 8765
```

The inspector is local at http://127.0.0.1:8765/; it renders candidate views and overlays on demand. Do not expose this inspection server publicly: it serves ground truth and original panoramas. Use `--no-visualization` to omit saved inspection overlays; the viewer can still render them on demand.

`dataset_info.json` registers ShareGPT records with image paths relative to the dataset directory. IDs are joined to rows via `manifest.json`. All history is simulated from known train panoramas, and references are actual earlier views. The source manifest hashes and source image hashes are recorded. Official Train and Test are checked by filename and image hash. Official source metadata does not establish relationships among distinct panoramas in the same physical scene: exclude these scenes from any future independent diagnostic set and verify scene groups before a formal split. This output is a smoke set, not a formally isolated evaluation set.

The 480×240 independent binary coverage grid uses exact spherical cell area and discrete pixel-center visibility. This is an approximation of field-of-view boundaries and differs from existing unweighted ERP-pixel coverage metrics; numbered model input is 1920×960, reference and current views are 1920×1080. Candidate MOVE has both yaw and pitch on 15° grids, including diagonal moves; out-of-bounds pitch and no-op actions are excluded. 180° yaw is unique; best ties are within 1e-12. Relative localization yaw uses [-180°, 180°). Candidate answers enumerate hundreds of legal moves and may exceed existing model generation or training sequence limits; assess token budgets before using for training or diagnostics. References are selected using an edge-density heuristic and may still be ambiguous; inspect them manually.

For a larger *future* local build, choose a new empty output and adjust both task counts and source count, for example:

```bash
/home/xiaofeng/miniconda3/envs/qwen_vl/bin/python -m data_builder.spatial_smoke \
  --source /home/xiaofeng/datasets/APRS/APRS_dataset \
  --output datasets/APRS_Spatial_500 --seed 42 \
  --memory-count 250 --localization-count 250 --source-count 100 \
  --min-steps 1 --max-steps 15 --split train --visualization
/home/xiaofeng/miniconda3/envs/qwen_vl/bin/python -m data_builder.validate_spatial_smoke \
  --dataset datasets/APRS_Spatial_500 --memory-count 250 --localization-count 250
```
