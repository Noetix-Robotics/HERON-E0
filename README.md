<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/scalabot-light.png">
    <img src="assets/scalabot-dark.png" alt="Scalabot" width="160">
  </picture>
</p>

<h1 align="center">
  HERON-E0<br>
  <sub><sup>Scaling Unified Skill Learning for Humanoid Loco-Manipulation</sup></sub>
</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2612.44790"><img src="assets/report.svg" alt="Technical Report on arXiv"></a>
  <a href="https://scalabot.noetixrobotics.com/blog/heron-e0"><img src="assets/blog.svg" alt="Technical Blog on Scalabot"></a>
  <img src="assets/huggingface.svg" alt="Hugging Face – Coming soon">
</p>

<p align="center">
  <img src="assets/teaser.png" alt="HERON-E0: unified motion pretraining, spatial interaction grounding, and cross-embodiment skill transfer" width="100%">
</p>

## 🚀 Overview

We introduce **HERON-E0**, a unified framework for humanoid loco-manipulation that learns reusable whole-body skills from approximately **10,000 hours of heterogeneous human and robot motion**. At its core, a single pretrained policy connects high-level task reasoning (System 2) to low-level motion tracking (System 0), supporting skill transfer across tasks and embodiments through a shared whole-body motion representation.

## 🌟 Key Contributions

- **Unified whole-body motion pretraining at scale.** HERON-E0 unifies heterogeneous task demonstrations and whole-body locomotion trajectories in a shared motion representation. A single System 1 policy is pretrained through future-motion prediction, providing a common initialization for native-action prediction and latent whole-body control.

- **Cross-task transfer and data efficiency.** The same pretrained policy can be fine-tuned for manipulation, navigation, whole-body motion generation, and real-world humanoid loco-manipulation. Increasing the scale of motion pretraining consistently reduces held-out prediction errors. Across five real-robot tasks, HERON-E0 improves mean success from **72% to 90%** over the baseline without motion pretraining, and matches its full-data performance with only **50% of the demonstrations**.

- **A mid-level 3D spatial interface.** **E0-Ground** localizes action-conditioned 3D interaction points and directions from language and RGB views, while **E0-Select** selects subtasks based on spatial cues and execution progress. Together, they connect task-level reasoning to whole-body execution. Adding spatial goals improves mean success from **86.7% to 100%** across three real-world manipulation tasks.

- **AFFORA-4M: large-scale 3D interaction grounding.** We construct **AFFORA-4M**, a dataset of **4,007,305** single-view and multi-view examples for action-conditioned 3D interaction grounding. It leverages scene geometry to ground interaction sites in a reference camera frame, including sites visible only from auxiliary views.

## 📋 Release Roadmap

- [x] Publish the [technical blog](https://scalabot.noetixrobotics.com/blog/heron-e0).
- [x] Publish the [technical report](https://arxiv.org/abs/2612.44790).
- [ ] Release the code.
- [ ] Release pretrained model checkpoints on Hugging Face.

⭐ Star this repository to stay updated on upcoming releases. Questions and feedback are welcome!

## 📚 Citation

If you use HERON-E0 in your research, please cite our paper.

```bibtex
@misc{wang2026herone0scalingunifiedskill,
      title={HERON-E0: Scaling Unified Skill Learning for Humanoid Loco-Manipulation}, 
      author={Puyue Wang and Zhiliang Zhu and Zijie Yang and Zihao Zhang and Yixuan Liu and Jiankun Yang and Yinhan Liu and Ruize Chen and Xiaobo Zhou and Yuxi Wu and Jiahui Yang and Ning Cheng and Shijie Zhao and Bangyu Qin and Shengtao Li and Miao Zhang and Zheyuan Jiang and Baorui Ma and Chen Yu},
      year={2026},
      eprint={2612.44790},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2612.44790}, 
}
```
