# Spherical Bench

Use the project qwen_vl environment:

```bash
python -m data_builder.spherical_bench
python -m data_builder.validate_spherical_bench
python -m unittest tests.test_spherical_bench tests.test_spherical_metrics
python -m tools.spherical_bench_viewer --port 8767
```

Open http://127.0.0.1:8767. The builder refuses to overwrite a nonempty output directory. `--source` and `--output` select input/output locations; the validator accepts `--source` and `--dataset`.

Reserve the source IDs and hashes in `panorama_reservation.json` from future spatial training. Overlap checks cover available APRS SFT v1–v4 and the GRPO train pool, prior spatial smoke datasets and official test; they cannot establish isolation from unmapped HOS sources or base model pretraining. Object box coverage is an ERP-pixel approximation, not an object-mask measurement; all object descriptions and recognizability need manual review. Task 4 uses a clean grid history without pose markers, not `render_numbered()`. Full original panoramas and labels are available only offline in metadata and never included in model input.
