# O2Jam 7K Level Predictor

Estimates O2Jam difficulty levels (`Lv. 4–180`) for 7-key osu!mania charts as a local real-time overlay for [tosu](https://github.com/KotRikD/tosu).

---

## tosu In-Game Overlay

1. Download `o2jam_level_predictor.zip` from [GitHub Releases](https://github.com/Huy317/o2jam-level-calc/releases) (or copy [`extension/o2jam_level_predictor`](extension/o2jam_level_predictor) into your `tosu/static/` folder).
2. Start **tosu** and **osu!**.
3. Open `http://127.0.0.1:24050/o2jam_level_predictor/` in your browser or add it as an OBS browser source.

- **Runs 100% locally:** Evaluates charts in the browser with WebAssembly ONNX Runtime — no internet connection or Python required.
- **Minimalist layout:** Sharp-edged dark box (`rgb(20, 20, 20)`), scrolling map title on top (only scrolls when too long), and big serif `Lv.123` text.
- **Rate aware:** Automatically adjusts timings for Double Time (`DT`/`NC`), Half Time (`HT`/`DC`), and custom osu! playback rates.
- **Configurable in the tosu dashboard:** Toggle song title, decimal precision, 3-mode live difficulty graph (`Off` / `Behind Level` / `Below`) with a dotted playhead tracking song select, editor, and gameplay, optional debug timing line (`read ms | model ms | events`), non-7K hiding, scale, and background opacity.

---

## Accuracy & How It Works

Model v3 reads exact millisecond note timings and long-note (LN) releases instead of a fixed 20ms grid, keeping short LNs (`<80 ms`), tight release gaps, and mirror symmetry intact. It was trained and fairly tested on **4,191** deduplicated O2Jam charts (`Private`, `NSJAM`, `DMJAM`, and `O2EZ`) aligned to the Private Server scale, ensuring no song (or remix of it) appeared in both training and testing.

- On unseen modern O2Jam charts, **half land within ±3.2 levels** (average miss **4.75 levels**; typically **±2.6–3.0** between Lv. 20 and Lv. 95).
- Balanced across pure-rice, hybrid, heavy-LN, and full-LN charts (no LN under-rating bias).
- Speed mods behave consistently (98% of tested charts increase strictly at every step from `0.75x` to `1.5x`).

For architecture details, training commands, and full benchmarks, see [docs/guide.md](docs/guide.md).

---

## Limitations

- **Personal playtesting ceiling:** I can only judge feel accurately up to ~Lv. 85. Higher-level ratings rely on community labels and benchmarks rather than first-hand playtesting.
- **Lv. 95–150 variance:** Harder charts have wider human rating disagreement and fewer examples (average miss ~7.7–9.4 levels). Ending-heavy boss charts (e.g., `POSSESSION`) can still read lower than their peak section.
- **SV gimmicks & cheese patterns:** Visual scroll-speed gimmicks are ignored, and `anmitsu`/manip charts (like `Chronos no Mori`) are rated by their legitimate pattern difficulty rather than cheesed difficulty.
- **Pure-rice 7K maps:** High-level pure-rice maps are rare in O2Jam datasets, so osu!mania/BMS rice ratings may need more real playtesting.
- **Hobbyist / AI-assisted project:** Built experimentally with AI assistance without formal ML training. Contributions and forks are welcome.

---

## License & Acknowledgments

MIT License. Special thanks to the [O2Jam osu!mania 7K Conversion Project](https://osu.ppy.sh/community/forums/topics/1831975), [o2jam-to-osu](https://github.com/LuzianU/o2jam-to-osu) for `.ojn` binary format reference, and [tosu](https://github.com/KotRikD/tosu).
