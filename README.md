# Predicting and Steering the Emergence of Capabilities in Neural Networks

*ICLR 2027* · [Paper](https://openreview.net/forum?id=g8eIA76cUD)

<p align="center"><img src="assets/overview.png" width="100%" alt="Overview of the training committor: prediction from restarts and intervention by targeted pulses"></p>

We introduce the training committor, the probability that a capability emerges within a fixed horizon from a given checkpoint, estimated by restarting training from that checkpoint many times. In small transformers and in a language model trained on natural text, most runs are effectively decided before the capability appears, and the committor predicts which runs will acquire it. A short burst of training data aligned with the capability can rescue nearly all runs the committor marks as unlikely to succeed, and the same restarts can rank interventions on a single run.

## Install

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked
```

## Reproduce

```bash
bash reproduce.sh
```

This runs the tests and recomputes the paper's numbers from the stored records. It runs offline on CPU and needs no model weights.

## Repository layout

| Path | Contents |
|---|---|
| `src/`, `scripts/` | library code and experiment scripts |
| `configs/`, `data/` | experiment configs and stored inputs |
| `results/` | stored records and figures |
| `tests/` | tests run by `reproduce.sh` |

## Citation

```bibtex
@inproceedings{garg2027predicting,
  title={Predicting and Steering the Emergence of Capabilities in Neural Networks},
  author={Garg, Arnav},
  booktitle={The Fifteenth International Conference on Learning Representations},
  year={2027},
  url={https://openreview.net/forum?id=g8eIA76cUD}
}
```

## License

MIT, see [LICENSE](LICENSE).
