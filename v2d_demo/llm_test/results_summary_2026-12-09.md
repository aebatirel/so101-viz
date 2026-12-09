| model | task | rep | dev successes per round (of 20) | best round | final (of 100), Wilson 95 % | final failures | rounds cut off | tokens in / out | model wall time |
|---|---|---|---|---|---|---|---|---|---|
| `gemini/gemma-4-26b-a4b-it` | lid | 1 | 0 0 0 0 0 | 5 | 0/100 (0.00-0.04) | grasp_miss 100 | 0 of 5 | 57k / 44k | 16 min |
| `gemini/gemma-4-26b-a4b-it` | pour | 1 | 0 0 0 0 - | 4 | 0/100 (0.00-0.04) | unreachable 92, grasp_miss 8 | 0 of 5 | 63k / 42k | 18 min |
| `gemini/gemma-4-26b-a4b-it` | slot | 1 | 0 0 1 0 0 | 3 | 1/100 (0.00-0.05) | dropped 31, grasp_miss 23, unreachable 19, jammed 17, not_seated 9 | 0 of 5 | 46k / 49k | 17 min |
| `gemini/gemma-4-31b-it` | lid | 1 | 0 0 0 0 0 | 5 | 0/100 (0.00-0.04) | unreachable 99, grasp_miss 1 | 0 of 5 | 54k / 23k | 11 min |
| `gemini/gemma-4-31b-it` | pour | 1 | 0 0 0 0 0 | 5 | 0/100 (0.00-0.04) | knocked_target 99, grasp_miss 1 | 0 of 5 | 53k / 24k | 11 min |
| `gemini/gemma-4-31b-it` | slot | 1 | 0 0 0 0 5 | 5 | 12/100 (0.07-0.20) | unreachable 72, not_seated 7, grasp_miss 5, dropped 3, jammed 1 | 0 of 5 | 48k / 23k | 12 min |
| `local/qwen3.8-27b-fp8` | lid | 1 | - - - - - | None | not run |  | 5 of 5 | 32k / 160k | 64 min |
| `local/qwen3.8-27b-fp8` | pour | 1 | - - - - - | None | not run |  | 5 of 5 | 32k / 160k | 64 min |
| `local/qwen3.8-27b-fp8` | slot | 1 | - - - - - | None | not run |  | 5 of 5 | 27k / 160k | 64 min |
| `local/qwen4-35b-a3b-fp8` | lid | 1 | - - 0 8 6 | 4 | 50/100 (0.40-0.60) | not_seated 45, grasp_miss 4, dropped 1 | 2 of 5 | 56k / 146k | 15 min |
| `local/qwen4-35b-a3b-fp8` | pour | 1 | - - - 0 0 | 5 | 0/100 (0.00-0.04) | crash 100 | 3 of 5 | 34k / 125k | 13 min |
| `local/qwen4-35b-a3b-fp8` | slot | 1 | - - - - 0 | 5 | 0/100 (0.00-0.04) | crash 100 | 3 of 5 | 30k / 111k | 12 min |
| `nvidia/nemotron-3-ultra-550b-a55b:free` | lid | 0 | 0 0 0 0 0 | 5 | not run |  | 0 of 5 | 67k / 71k | 37 min |
| `nvidia/nemotron-3-ultra-550b-a55b:free` | slot | 0 | 0 0 0 0 11 | 5 | not run |  | 0 of 5 | 49k / 23k | 12 min |
| `nvidia/nemotron-3.5-super-vl:free` | lid | 1 | - - - 0 0 | 5 | 0/100 (0.00-0.04) | unreachable 100 | 3 of 5 | 36k / 145k | 33 min |
| `nvidia/nemotron-3.5-super-vl:free` | pour | 1 | - - - 0 0 | 5 | 0/100 (0.00-0.04) | unreachable 96, grasp_miss 4 | 3 of 5 | 33k / 143k | 28 min |
| `nvidia/nemotron-3.5-super-vl:free` | slot | 1 | - - - 0 0 | 5 | 0/100 (0.00-0.04) | grasp_miss 99, perception 1 | 2 of 5 | 33k / 106k | 20 min |

| reference program | task | final (of 100), Wilson 95 % | failures | code |
|---|---|---|---|---|
| `programs/slot.py` | slot | 100/100 (0.96-1.00) | - | 437c680 |
| `programs/lid.py` | lid | 100/100 (0.96-1.00) | - | cf03668 |
| `programs/pour.py` | pour | 100/100 (0.96-1.00) | - | 3fa9ad0 |
