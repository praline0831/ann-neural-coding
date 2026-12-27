"""The eight input noise levels shared by extraction and analysis."""

NOISE_RUNS = {None: 0.1, "s001": 0.01, "s002": 0.02, "s003": 0.03, "s005": 0.05,
              "s02": 0.2, "s03": 0.3, "s04": 0.4}


def noisy_filename(tag):
    return "noisy.npz" if tag is None else f"noisy_{tag}.npz"


SIGMA_FILES = {sigma: noisy_filename(tag) for tag, sigma in NOISE_RUNS.items()}
SIGMAS = sorted(SIGMA_FILES)
