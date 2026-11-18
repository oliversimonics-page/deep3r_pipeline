# GPU environment (nipg1), as used for the 2026-11 experiments

Recorded 2026-11-18 so the VGGT-Omega runs can be reproduced.

| Item | Value |
|---|---|
| Interpreter / framework | Python 3.11.16, torch 2.5.1+cu121 (CUDA 12.1) in `~/RoboCamStreamProcessing/.venv-cut3r` |
| VGGT-Omega code | `~/deep3r_replay/third_party/vggt-omega`, commit `48b23c8ce72c` |
| VGGT (1B) code | `~/deep3r_replay/third_party/vggt`, commit `a288dd0f1478` (weights deleted after the test) |
| VGGT-Omega weights | `~/deep3r_replay/models/vggt_omega_1b_512.pt`, 4 576 706 117 bytes, SHA-256 `c02da418b18bb01d0392598d3f6147366bcde1bb70fd08a5e3bf7925b0667934` (`datasets/weights_2026-11-11.yaml`) |
| Server code (CUT3R path) | `~/RoboCamStreamProcessing`, commit `6bfb4c2fc5bd`, branch `feature/lidar-diag` |
| GPUs | nipg34/35/36: Titan RTX 24 GB (compute capability 7.5: fp16, bf16 is emulated); nipg4/5: GTX 1080 8 GB (too small) |
| Run settings | `VGGTOmega(autocast=False)` wrapped in `torch.autocast("cuda", dtype=torch.float16)`; 512 px preprocessing; windows of 32 frames, overlap 8 |
| Pipeline venv (CPU tests) | `~/deep3r_pipeline/.venv` (Python 3.12.3, numpy 2.5.5, pytest, pyyaml, rosbags 0.11.9) |
| Licence | VGGT-Omega is CC-BY-NC (non-commercial) |
