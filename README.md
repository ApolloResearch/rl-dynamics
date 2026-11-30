# RL dynamics

Code for Apollo Research’s RL dynamics project, implementing our Trait Selection Decomposition (TSD) method to study
how trait rates change during RL in UK AISI’s open-source emergent-misalignment setup and in a controlled toy setting
for metagaming.

At each optimizer step, the instrumented runs collect readout rollouts and save per-rollout gradient sketches. TSD
uses these to estimate the first-order change in a trait’s readout rate and split it into *direct selection* and a
*within-class term*. See [our paper](https://apolloresearch.ai/uploads/toward-a-science-of-rl-dynamics.pdf) for details.

| Folder | What |
|---|---|
| [`tsd-uk-aisi-natural-em/`](tsd-uk-aisi-natural-em/) | Instrumented re-runs of the UK AI Security Institute's reward-hacking experiment: their [reward-hacking-misalignment](https://github.com/UKGovernmentBEIS/reward-hacking-misalignment) code with Apollo Research's changes and additions, and docs for analysing the published runs and for training. |
| [`tsd-rl-diversity-toy-companies/`](tsd-rl-diversity-toy-companies/) | The company-preference toy model: a GRPO trainer in which a small model writes code for ten fictional companies. |

Each folder stands by itself: start at its README.

## Data

The runs' data is on HuggingFace, in the collection
[apollo-research/rl-dynamics](https://huggingface.co/collections/apollo-research/rl-dynamics), as datasets named
`apollo-research/rl-dynamics-…`. For the reward-hacking runs,
[tsd-uk-aisi-natural-em/README.md](tsd-uk-aisi-natural-em/README.md) lists them and
[docs/data.md](tsd-uk-aisi-natural-em/docs/data.md) shows how to analyse one. The toy model's README has a worked
example on one of its runs.

## Who wrote this

The code that Apollo Research added to this repository was written at Apollo Research, and the published data comes from
experiments run at Apollo Research. That code is in `tsd-rl-diversity-toy-companies/` and in `tsd-uk-aisi-natural-em/`
outside `reward-hacking-misalignment/`, apart from what each folder's `THIRD_PARTY_NOTICES.md` lists; inside
`reward-hacking-misalignment/` it is mixed with UK AISI's, whose copyright notice is in that folder's `LICENSE`.

## Licence

Apollo Research's code is under the MIT licence ([LICENSE](LICENSE)). Each folder's `THIRD_PARTY_NOTICES.md` lists the
material from other projects in it and its licences.
