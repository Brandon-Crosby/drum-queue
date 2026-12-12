# Folded percussion level guard

Combining the two kit models can produce percussion with more average power
than the entire drum input. The guard applies one gain to that output after
folding toms and cymbals into percussion. Kick, snare and hats are unchanged.
Single-model splitting is unchanged.

The gain is `min(1, sqrt(input_power / percussion_power))`, shared by both
channels for the entire track. Silent inputs are left alone. This corrects
level; it does not improve source separation or change the waveform's timbre.
If the guard cannot reread the input, the sample rates or shapes differ, or
the audio contains non-finite values, it logs the reason and exports the
original folded stems.
It adds no model calls, packages or interface changes.

## Evaluation

The fixed rule was selected with five source-grouped TRAIN folds. No
development or confirmation audio selected its ratio.

| Check | Result |
| --- | --- |
| TRAIN: 403 excerpts, 86 sources | Out-of-fold source-mean stereo SNR +0.228 dB; worst excerpt −0.009 dB |
| Development: 47 excerpts | Four affected excerpts from two sources; mean mono waveform SNR +0.331 dB; no mono/stereo SNR decline |
| Six additional development excerpts | No changes |
| Full 24-track production benchmark | All outputs byte-identical; original regression gate passes |
| Three previously unused sources, six native eight-second excerpts | No changes; confirmation checks pass |
| Affected development source through the complete Demucs-plus-kit chain | Guard inactive; no benefit demonstrated on that production-path example |
| Product parity | Exact sample equality with the evaluated rule on all 456 cached examples |
| WAV export | Representative corrected 24-bit files differ from the intended samples only by quantization, at most 1.2e−7 |
| Listening: two corrected percussion examples | User confirmed detail and attack are intact |

Development SI-SDR changes were below 6e−9 dB. Projection-purity differences
were below 3e−6 percentage points, and no attack crossed the historical
missing-hit threshold. These are measured invariants, not a claim of 90%
separation accuracy. The independent sources did not activate the guard, so
they establish unchanged output on those examples, not new improvement.

Mixture power is a heuristic bound: real sources can cancel in a mix. These
tests do not guarantee improvement on every recording. Keep the per-track
results and listening check alongside the aggregate scores when reviewing.

Run `python -m unittest discover -s tests -v`. The added tests cover folding
before adjustment, unchanged ordinary exports, stereo/mono handling, invalid
audio and rate mismatch, and the actual ComboKit-to-24-bit-WAV path. Hub build
and watcher tests also pass. No model weights or private audio are included.
