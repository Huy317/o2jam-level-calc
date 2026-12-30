# O2Jam 7K Level Predictor

Estimates O2Jam difficulty levels (`Lv. 4–180`) for 7-key osu!mania charts as a local real-time overlay for [tosu](https://github.com/KotRikD/tosu).


## tosu In-Game Overlay

1. Download `o2jam_level_predictor.zip` from [GitHub Releases](https://github.com/Huy317/o2jam-level-calc/releases) (or copy [`extension/o2jam_level_predictor`](extension/o2jam_level_predictor) into your `tosu/static/` folder).
2. Start **tosu** and **osu!**.
3. Open `http://127.0.0.1:24050/o2jam_level_predictor/` in your browser or add it as an OBS browser source.

Additional display options (song title, decimal precision, difficulty graph layout, scale, opacity, and more) can be toggled in the tosu dashboard settings.

<table>
  <tr>
    <td><img src="assets/img1.png" alt="O2Jam 7K Level Predictor overlay showing Lv.87 on Mmmmmmm"></td>
    <td><img src="assets/img2.png" alt="O2Jam 7K Level Predictor overlay showing Lv.150 on Blue Zenith"></td>
  </tr>
</table>


## Accuracy & How It Works

The model reads exact millisecond note timings and long-note (LN) releases, preserving short LNs (`<80 ms`), tight release gaps, and left-right mirror symmetry. It was trained and evaluated on **4,191** deduplicated O2Jam charts (`Private`, `NSJAM`, `DMJAM`, and `O2EZ`) aligned to the Private Server scale, ensuring no song (or remix of it) appeared in both training and testing.

- **Overall accuracy (unseen modern O2Jam charts):** half land within **±3.2 levels**, with an overall average miss of **4.75 levels**:
  - **Lv. 1–20:** half within **±1.6**, average miss **2.3**
  - **Lv. 20–95:** half within **±2.6–3.0**, average miss **3.6–3.9**
  - **Lv. 95–150:** half within **±6.0–7.7**, average miss **7.7–9.4**
  - **Lv. 150+:** half within **±4.4**, average miss **6.1**
- Consistent across hybrid, heavy-LN, and full-LN O2Jam charts (no LN under-rating bias); low-level pure-rice charts also score cleanly, though high-level pure-rice maps need more playtesting.
- Speed mods behave consistently (98% of tested charts increase strictly at every step from `0.75x` to `1.5x`).

For architecture details, training commands, and full benchmarks, see [docs/guide.md](docs/guide.md).


## Using the Model Standalone

You don't need tosu to use the predictor in your own scripts, bots, or apps. The shipped model is a standard ONNX file at [`extension/o2jam_level_predictor/model.onnx`](extension/o2jam_level_predictor/model.onnx) (~6.2 MB) and runs anywhere ONNX Runtime is supported (Python, JavaScript/Node.js, browser, C#, etc.).

To predict a 7K `.osu` or `.ojn` chart, convert its notes into inputs with [`o2calc/parser.py`](o2calc/parser.py) + [`o2calc/events.py`](o2calc/events.py) (Python) or [`extension/o2jam_level_predictor/events.js`](extension/o2jam_level_predictor/events.js) (JavaScript), then pass `ev_feat`, `ev_bin_idx`, and `n_bins` into `model.onnx` to get `predicted_level` and a 1-second `strain_curve`.


## Limitations

- **Lv. 95–150 variance:** Harder charts have wider human rating disagreement and fewer examples (average miss ~7.7–9.4 levels). Ending-heavy boss charts (e.g., `POSSESSION`) can still read lower than their peak section.
- **SV gimmicks & cheese patterns:** Visual scroll-speed gimmicks are ignored, and `anmitsu`/manip charts (like `Chronos no Mori`) are rated by their legitimate pattern difficulty rather than cheesed difficulty.
- **Pure-rice 7K maps:** High-level pure-rice maps are rare in O2Jam datasets, so osu!mania/BMS rice ratings may need more real playtesting.
- **Hobbyist / AI-assisted project:** Built experimentally with AI assistance without formal ML training. Contributions and forks are welcome.


## License & Acknowledgments

[MIT License](LICENSE). Special thanks to the [O2Jam osu!mania 7K Conversion Project](https://osu.ppy.sh/community/forums/topics/1831975), [o2jam-to-osu](https://github.com/LuzianU/o2jam-to-osu) for `.ojn` binary format reference, and [tosu](https://github.com/KotRikD/tosu).
