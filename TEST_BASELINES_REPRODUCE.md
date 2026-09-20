# Reproducir la suite ctest de parakeet.cpp contra baselines NeMo

Cómo regenerar los baselines/ggufs y correr la suite completa (resultado: **61/62
pass, 0 fail, 1 skip**). Todo en contenedores efímeros (CPU, sin CUDA). El equipo
tiene iGPU AMD; los `gen_*.py` cargan con `map_location="cpu"`.

## Dos imágenes (Python 3.12)

- **NeMo 2.7.3** (release) — sirve para 110m, EOU-120m, ctc-0.6b:
  `pip install torch --index-url https://download.pytorch.org/whl/cpu` + `pip install "nemo_toolkit[asr]" gguf soundfile`
- **NeMo git main (3.1.0)** — necesaria para **nemotron** (2.7.3 no trae
  `rnnt_bpe_models_prompt`) y para **rnnt-0.6b** (su convert *se cuelga* con 2.7.3,
  deadlock de futex; con 3.1.0 va):
  `pip install "nemo_toolkit[asr] @ git+https://github.com/NVIDIA/NeMo.git" gguf soundfile`

Montar el repo parakeet.cpp en `/src:ro`, una caché HF en `/hf` (`-e HF_HOME=/hf`),
y un dir de salida en `/out`.

## Generación (cwd /tmp dentro del contenedor)

| Artefacto | Comando | Imagen |
|---|---|---|
| `pk110m.gguf` | `convert_parakeet_to_gguf.py --model nvidia/parakeet-tdt_ctc-110m --dtype f32` | 2.7.3 |
| `baseline.gguf` | `gen_nemo_baseline.py --model ...110m --audio clip.wav` | 2.7.3 |
| `baseline_speech.gguf` | `gen_nemo_baseline.py --model ...110m --audio speech.wav` | 2.7.3 |
| `baseline_ts.gguf` | `gen_nemo_baseline.py --model ...110m --audio speech.wav --timestamps` | 2.7.3 |
| `baseline_local.gguf` | `gen_nemo_baseline.py --model ...110m --audio speech.wav --att-context-size 64` | 2.7.3 |
| `pk-eou.gguf` | `convert ... --model nvidia/parakeet_realtime_eou_120m-v1 --dtype f32` | 2.7.3 |
| `baseline_eou.gguf` | `gen_nemo_baseline.py --model ...eou --audio speech.wav` | 2.7.3 |
| `baseline_eou_stream.gguf` | `gen_stream_baseline.py --model ...eou --audio speech.wav` | 2.7.3 |
| `baseline_eou_reset.gguf` | `gen_stream_reset_baseline.py --model ...eou --audio speech.wav` | 2.7.3 |
| `ctc06.gguf` | `convert ... --model nvidia/parakeet-ctc-0.6b --dtype f32` | 2.7.3 |
| `nemotron.gguf` | `convert ... --model nvidia/nemotron-3.5-asr-streaming-0.6b --dtype f32` | **git** |
| `baseline_nemotron.gguf` | `gen_nemo_baseline.py --model ...nemotron --audio speech.wav --lang en` | **git** |
| `rnnt06.gguf` | `convert ... --model nvidia/parakeet-rnnt-0.6b --dtype f32` | **git** |
| `baseline_rnnt06.gguf` | `gen_nemo_baseline.py --model ...rnnt-0.6b --audio speech.wav` | **git** |

(El `tdt-0.6b-v3` ya está en `models/parakeet-cpp/` como q8 — sirve tal cual.)

## Correr la suite

Construir con `-DPARAKEET_BUILD_TESTS=ON -DPARAKEET_GGML_VULKAN=ON`. **Correr en
CPU** (`PARAKEET_DEVICE=cpu`): en la iGPU Vulkan fp16/coopmat, 6 tests de paridad de
tensores exceden tolerancia (mel_gpu, subsampling, relpos_attention*, conformer_batch)
— es precisión del backend, no lógica (verdes en CPU).

Env-vars → tests:
- `PARAKEET_TEST_GGUF`=pk110m, `_BASELINE`=baseline, `_BASELINE_SPEECH`, `_BASELINE_TS`, `_BASELINE_LOCAL`
- `PARAKEET_TEST_GGUF_EOU`=pk-eou, `_BASELINE_EOU`, `_BASELINE_EOU_STREAM`, `_BASELINE_EOU_RESET`
- `PARAKEET_TEST_GGUF_CTC`=ctc06
- `PARAKEET_TEST_GGUF_NEMOTRON`=nemotron, `_BASELINE_NEMOTRON`, `_NEMOTRON_WAV`=tests/fixtures/speech.wav
- `PARAKEET_TEST_GGUF_06B`=models/parakeet-cpp/tdt-0.6b-v3-q8_0.gguf, `_06B_TEXT`="Well, I don't wish to see it any more, observed Phoebe, turning away her eyes. It is certainly very like the old portrait."
- `PARAKEET_TEST_GGUF_RNNT`=rnnt06 (+ para `transducer_greedy_batch_rnnt`, `PARAKEET_TEST_BASELINE`=baseline_rnnt06, que es 128-mel → corre aparte de los del 110m)

`check_convert`/`check_baseline`: registrar con `-DPARAKEET_PY=<wrapper>` donde el
wrapper hace `podman run ... <imagen NeMo> python "$@"` montando el repo en su MISMA
ruta (para que `__file__` resuelva) + caché HF + `HF_HUB_OFFLINE=1`.

## El único skip que queda: `test_relpos_attention_local`
No es parámetro de fixture. Probado con W=64 y W=32: el `got` del C++ es **idéntico**
(no depende de la ventana) mientras el `ref` de NeMo sí → **parity-gap real en
`forward_local` (atención local no-chunked) del C++ vs `rel_pos_local_attn` de NeMo**.
Sus hermanos `_chunked`/`_memory` pasan (referencia interna). Candidato a issue/PR
upstream aparte del fix de streaming.
