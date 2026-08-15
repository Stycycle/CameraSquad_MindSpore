<p align="center">
  <img src="assets/camerasquad-logo.png" alt="CameraSquad" width="820">
</p>

# CameraSquad MindSpore

CameraSquad 的纯 MindSpore 推理版本，面向 Ascend NPU。仓库只保留
ReCamMaster 多视角推理实际使用的运行代码、示例数据和检查工具。

## 功能状态

- MindSpore 原生 T5、Wan2.2 TI2V DiT、VAE 和 CameraSquad 权重加载。
- ReCamMaster 相机轨迹、相对位姿和 ray map 生成。
- 单输入视频生成 6 个目标相机视角。
- MindSpore 原生随机噪声与 Ascend 分阶段模型加载。
- 已完成真实 Ascend 端到端推理验证。

当前版本只提供推理，不包含训练、旧版 metadata 数据集和未使用的 Wan
扩展管线。

## 目录

```text
CameraSquad_MindSpore/
  diffsynth_ms/                 # MindSpore 运行实现
  examples/recammaster_case_000 # 最小 ReCamMaster 示例
  scripts/run_inference.sh      # 快速运行脚本
  tools/check_vae_roundtrip.py  # VAE 重建检查
  inference_ca_ms.py            # 推理入口
```

## 环境

要求 Linux、Python 3.10+、Ascend NPU，以及与本机 CANN 和驱动匹配的
MindSpore Ascend 版本。

先安装与目标机器 CANN/驱动匹配的 MindSpore Ascend 包，再安装其余依赖：

```bash
pip install -r requirements.txt
```

## 模型文件

运行前准备已经转换为 MindSpore 格式的模型文件：

| 参数 | 文件 |
| --- | --- |
| `--text-encoder` | Wan UMT5 `.ckpt` |
| `--dit-path` | Wan2.2 TI2V DiT `.ckpt` 分片 |
| `--vae` | Wan2.2 VAE `.ckpt` |
| `--checkpoint` | CameraSquad `.ckpt` |
| `--tokenizer-path` | 本地 UMT5 tokenizer 目录 |

T5、DiT 和 VAE 的每个 `.ckpt` 旁边需要保留转换时生成的
`.manifest.json`，加载器用其中的 `component` 字段识别模型类型。

## 推理

先按实际文件名修改 `scripts/run_inference.sh` 中的模型路径，然后执行：

```bash
bash scripts/run_inference.sh
```

也可以直接运行：

```bash
python inference_ca_ms.py \
  --reference-video examples/recammaster_case_000/input_video.mp4 \
  --recammaster-camera-json examples/recammaster_case_000/cameras/camera_extrinsics.json \
  --recammaster-input-cam 4 \
  --recammaster-target-cams 1 2 5 3 8 6 \
  --text-encoder output/t5.ckpt \
  --dit-path output/dit-00001.ckpt output/dit-00002.ckpt output/dit-00003.ckpt \
  --vae output/vae.ckpt \
  --checkpoint ca_ckpt/CameraSquad-CA.ckpt \
  --tokenizer-path Wan2.2-TI2V-5B/google/umt5-xxl \
  --device-target Ascend \
  --device-id 0 \
  --seed 200 \
  --num-inference-steps 50 \
  --output-dir outputs_camerasquad
```

默认输出 `output0.mp4` 到 `output5.mp4`，顺序与
`--recammaster-target-cams` 一致。快速检查参数和文件路径时，在完整命令末尾
加 `--check-only`。

## 检查工具

检查转换清单：

```bash
python tools/inspect_conversion_manifests.py output/*.manifest.json
```

检查 VAE 编解码：

```bash
python tools/check_vae_roundtrip.py \
  --reference-video examples/recammaster_case_000/input_video.mp4 \
  --vae output/vae.ckpt \
  --device-target Ascend \
  --device-id 0 \
  --output-dir outputs_vae_roundtrip
```

## 常见问题

- `Alloc failed`：所选 NPU 剩余显存不足。先检查设备上的其他进程，或更换
  `--device-id`。
- 模型无法识别：确认 `.ckpt.manifest.json` 与对应权重位于同一目录，且
  `component` 为 `t5`、`dit` 或 `vae`。
- CameraSquad 权重加载时，30 个 `dit.blocks.*.modulation_cam` 缺失项属于
  预期；其他未映射、形状不匹配或 unexpected key 需要检查。

## License

[Apache License 2.0](LICENSE)
