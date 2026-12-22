# Heron-E0 attribution

The [MIT license](LICENSE) covers the original Heron-E0 code and the contributors’ own modifications to the weights. Third-party material retains its original notices and terms.

* The vision-language model and processor derive from [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct). See [Apache License 2.0](licenses/Apache-2.0.txt). The model parameters have been adapted for Heron-E0.
* The action encoder and cross-attention implementation in `models/groot_fm` derive from NVIDIA code via [starVLA](https://github.com/starVLA/starVLA). They include changes for timestep conditioning and attention precision. Their source headers and [Apache License 2.0](licenses/Apache-2.0.txt) apply.
* The sensor transform in `humano/data_specs/ood_sensor_noise.py` and the HTTP transport in `server.py` and `client.py` come from [HUMANO](https://github.com/Symbiosis-Robotics/HUMANO) with package imports adapted for standalone use. See the [HUMANO license](licenses/HUMANO.md) and [SIMPLE notice](licenses/docs/third-party-notices.md).
* The SMPL-H joint hierarchy in `humano/engine/e0core/viz/skeleton.py` follows [GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/main/gear_sonic/trl/utils/smplx/smplx_utils.py) ([Apache License 2.0](licenses/Apache-2.0.txt)). The keypoint layout references [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T).

The dataset, simulator, SONIC decoder, robot firmware and motor controller are external dependencies.
