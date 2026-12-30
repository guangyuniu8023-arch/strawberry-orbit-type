# strawberry-orbit-type (草莓粉环绕字带)

In-app Agent skill: full 360-degree tilted 3D orbiting condensed text ribbon with true front/back portrait occlusion (草莓粉环绕字带, 30fps 6s MP4) and bundled offline segmentation

- **Effect ID**: `b5-02`
- **Output**: MP4 720×960 · 6.0s
- **In-App Compliant**: 100% offline deterministic rendering (Python stdlib + Pillow + NumPy + ffmpeg), bundled OFL fonts, zero external APIs or runtime downloads, validated with `creation-skill-creator` 7-gate strict preflight (`0 errors, 0 warnings`).

## Quick Usage

See [SKILL.md](SKILL.md) for the full in-app execution contract and [references/params.md](references/params.md) for all JSON parameters.

```bash
python3 scripts/render.py --out outputs --config-json '{"source": "input.jpg"}'
```

## License

MIT (see [LICENSE](LICENSE); bundled fonts licensed under SIL OFL 1.1 in `assets/fonts/OFL.txt`).
