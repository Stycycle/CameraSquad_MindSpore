LOG="run_$(date +%Y%m%d_%H%M%S).log"

python inference_ca_ms.py \
  --reference-video examples/recammaster_case_000/input_video.mp4 \
  --recammaster-camera-json examples/recammaster_case_000/cameras/camera_extrinsics.json \
  --recammaster-input-cam 4 \
  --recammaster-target-cams 1 2 5 3 8 6 \
  --text-encoder output/t5.ckpt \
  --dit-path output/dit-*.ckpt \
  --vae output/vae.ckpt \
  --checkpoint ca_ckpt/CameraSquad-CA.ckpt \
  --tokenizer-path Wan2.2-TI2V-5B/google/umt5-xxl \
  --seed 200 \
  --num-inference-steps 20 \
  --output-dir outputs_camerasquad \
  "$@" \
  2>&1 | tee "$LOG"
