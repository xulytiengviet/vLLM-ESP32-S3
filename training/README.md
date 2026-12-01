# CVNSS4.0 Nano-317K — experimental research track

Reference host training, not MCU firmware. Existing Student-396K remains unchanged. The new architecture has 286 IDs, D=96, L=4, Q=4, KV=1 (MQA), head=24, FF=256, RMSNorm eps=1e-6, GELU, RoPE base 10000, tied embeddings, no biases. Linear weights 288,768; embedding and norm 28,320; total 317,088. INT4 KV: 2 × 4 × 256 × (12+4)=32,768 B vs 106,496 B (104 KiB) in 396K. Export: 185,568 B tensor payload including 24 FP32 scales; excludes headers/metadata/firmware. Ternary QAT uses scaled {-1,0,+1} weights; INT4 fake quantization of KV vectors. No native ternary hardware claim.

## Copy and run on Colab
Use CPU for deterministic smoke; CUDA may require CUBLAS_WORKSPACE_CONFIG=:4096:8 set before importing torch. No private converter required for the public literal fixture.
```python
!git clone https://github.com/xulytiengviet/vLLM-ESP32-S3.git
%cd vLLM-ESP32-S3
!pip install torch==2.6.0 numpy==2.2.6
!python training/nano317.py --steps 20 --qat-steps 10 --seed 42 --device cpu --out /content/nano317
!cat /content/nano317/report.json
```
The fixture is synthetic, UTF-8 literal only, not CVNSS data; tiny size and frequency bias mean scores are not Vietnamese accuracy evidence. For independent reproduction, record commit SHA, Python/Torch versions, dataset digest, seed and hardware. Run three seeds (42,123,2026). No claim of cross-device bit-exact floating-point output.

## Authorized CVNSS data
Use local authorized converter 5.0 Audit-Safe to produce JSONL; preserve protected literals and reversible metadata externally. Each row: split (train/dev/test), group (source document/template family), task (accent/deletion/collision/intent), prompt_ids (0..282), candidates (2..16 distinct nonempty ID arrays), gold (zero-based index). Candidate sequences are teacher/human verified. No BOS/EOS/PAD in content. Example schema only: {"split":"train","group":"source-001","task":"accent","prompt_ids":[0,26],"candidates":[[1],[2]],"gold":0}. Repeat with independently grouped dev/test. This loader checks exact prompt duplicates and group overlap, not semantic near duplicates, codec accuracy or provenance; those require independent data audit. Candidate coverage must be measured on the full unfiltered test set including missing-gold cases; this script measures ranking only conditional on supplied gold. Never upload a proprietary converter or restricted data to Colab without permission. For real data:
```bash
python training/nano317.py --data /authorized/candidates.jsonl --steps 3000 --qat-steps 1000 --seed 42 --device cpu --out /tmp/nano-real
```
This trainer implements supervised candidate ranking (length-normalized conditional log likelihood including EOS), not broad pretraining, distillation, G2P or free chat. FP32 and Trit+INT4 branches start from same warmup and get equal steps/sample order. Test is for final reporting, select on dev only; freeze data/config before opening test. The output NPZ is a new ABI, **not accepted by the 396K exporter**.

## Priority before scaling
Historical Student diagnostic (200 per task, oracle span): accent frequency 71.5%, FP32 53%, Trit 56%; deletion frequency 70%, FP32 47%, Trit 48.5%. Improve candidate recall, frequency baseline, context ranker and calibrated abstention; only scale if controlled ablation shows capacity is the bottleneck. Router: confirmed symbolic mapping bypasses neural; ambiguous candidates use ranker; literal stays exact; unknown abstains. B27-G2P and CIR typed IR are external interfaces until embedded implementations are tested. Deterministic logic and safety gate validate actions independently.

## Stable release gates
See [STABLE.md](STABLE.md). No checkpoint, converter or derived private dictionary redistributed. MIT code only; corpus/checkpoint permissions separate.
