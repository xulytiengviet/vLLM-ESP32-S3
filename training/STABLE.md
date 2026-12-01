# Stable acceptance — Nano-317K
All gates pending unless backed by versioned, independently reproducible evidence. Never transfer 396K or English benchmarks to 317K.
| Gate | Acceptance | Evidence |
|---|---|---|
| Data rights/provenance | source/license/revision/hash documented; no cross-group or near-duplicate leakage | data card and audit |
| Codec/literal | 100% round trip with metadata; literal byte equality, 56 ambiguity and 5 critical collision groups handled | independent golden suite |
| Base27/Trit | 27/27 reversible; exact unpack of all exported linear weights | host tests |
| Candidate coverage | >=95% gold recall on unfiltered held-out accent/deletion sets | labeled independent corpus |
| Quality | each task beats train-only frequency baseline, paired bootstrap 95% CI lower bound >0; >=3 seeds | raw predictions, frozen test |
| Logic/intent | >=95% verified task exact match; all invalid IR rejected; abstention coverage/error reported | adversarial test |
| Quantization | equal-budget comparison; <=2 percentage point task loss vs FP32 | report and ablation |
| Runtime parity | >=99% top1 on same quantization, finite logits, documented error tolerance; INT4 incremental vs full | C++/PyTorch traces |
| MCU | ESP32-S3 4MB flash, PSRAM heap zero, measured SRAM system <=384 KiB target, min free internal >=32 KiB | linker map + board logs |
| Speed | median decode >=9.33 tok/s on frozen workload; 20 target; TTFT/p95, characters/s and joules/syllable | >=100 runs and power trace |
| Reliability | 24h WiFi+inference soak with zero reboot/OOM; no unbounded heap loss | serial/heap logs |
| Offline | no external API/CDN; no converter or private weights distributed without rights | network capture, license audit |
| Integration | G2P phonemes and typed CIR validated against independent golden outputs; no unconfirmed physical action | integration tests |
| Reproduction | clean checkout, pinned dependencies, seeds 42/123/2026, SHA-256 and independent reproduction | signed/versioned reports |
Current public host fixture training is only a software smoke test. 317K MCU runtime/export compatibility, actual Vietnamese quality, independent validation and board measurement remain pending. Stable must remain false until all required gates pass.
