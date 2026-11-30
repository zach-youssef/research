# Data sources: licence and terms

Third-party research data (replays, videos, datasets) must stay within its licence and the
ethical bounds of fair use. Before a source is downloaded or used, record it here:

- its terms (link and quote), whether download, research use and training are allowed, the
  attribution it needs, and whether its creators consented to reuse;
- a verdict: **usable**, **ask the owner**, or **avoid**.

A missing licence means **not cleared**. Nothing is downloaded from a source that isn't cleared,
and no third-party or derived data is committed unless its licence allows redistribution.
Figures in reports keep their licence notes.

| Source | Terms (link / quote) | Download | Research / training | Attribution | Creator consent | Verdict |
|---|---|---|---|---|---|---|
| **RL Unplugged Atari** (`gs://rl_unplugged`, `atari_episodes_ordered`; 46 games, DeepMind's offline RL suite; the `gs://rl_unplugged/atari_episodes_ordered` path comes from `_INPUT_FILE_PREFIX` in https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/rl_unplugged/rlu_atari/rlu_atari.py) | https://github.com/google-deepmind/deepmind-research/blob/master/rl_unplugged/README.md: "The data is available under [RL Unplugged GCP bucket]". The README states no licence for the data. The repository's LICENSE (Apache-2.0, https://github.com/google-deepmind/deepmind-research/blob/master/LICENSE) covers the code. Derived from the DQN Replay Dataset (Agarwal et al. 2020, https://github.com/google-research/batch_rl, `gs://atari-replay-datasets`; the RL Unplugged README, lines 31-37, says the data follows that protocol, five DQN runs per game), whose README also states no data licence. The TFDS catalog page (https://www.tensorflow.org/datasets/catalog/rlu_atari) is CC BY 4.0, but that licenses the page, not the data. | Not stated. The bucket was readable with a signed-in gcloud account on 2026-11-28; no terms were shown | Not stated | Cite Gulcehre et al. 2020, "RL Unplugged: Benchmarks for Offline Reinforcement Learning" (https://arxiv.org/abs/2006.13888), and the upstream DQN Replay Dataset: Agarwal et al. 2020, "An Optimistic Perspective on Offline Reinforcement Learning" (https://arxiv.org/abs/1907.04543) | Not stated. The games are Atari titles, whose ROM rights are separate (ROMs follow the ROM rule and are never used from here) | **Ask the owner**: both DeepMind (RL Unplugged, via the deepmind-research repository) and the Google Research batch_rl authors (DQN Replay, via the batch_rl repository); the groups overlap. Not cleared until they answer in writing. Checked 2026-11-30 |
