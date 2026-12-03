#!/usr/bin/env python3
"""Voice for the short video: reads promo_narration.json and writes one WAV per line plus durations.json.

Speech: Kokoro-82M (Apache-2.0), run locally on the CPU through kokoro-onnx; nothing is sent to a service.
  pip install kokoro-onnx soundfile
  model files: kokoro-v1.0.onnx and voices-v1.0.bin from github.com/thewh1teagle/kokoro-onnx releases (model-files-v1.0)

Usage: python make_narration.py --model <dir with the two model files> --out <dir> [--voice af_heart] [--speed 1.0]
"""
import argparse
import json
import os

import soundfile as sf
from kokoro_onnx import Kokoro

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--voice', default='af_heart')
    ap.add_argument('--speed', type=float, default=1.0)
    a = ap.parse_args()
    k = Kokoro(os.path.join(a.model, 'kokoro-v1.0.onnx'), os.path.join(a.model, 'voices-v1.0.bin'))
    nar = json.load(open(os.path.join(HERE, 'promo_narration.json')))
    os.makedirs(a.out, exist_ok=True)
    dur = {}
    for seg in nar['segments']:
        for i, ln in enumerate(seg['lines']):
            samples, sr = k.create(ln.get('say', ln['text']), voice=a.voice, speed=a.speed, lang='en-us')
            name = f"{seg['id']}_{i}.wav"
            sf.write(os.path.join(a.out, name), samples, sr)
            dur[name] = round(len(samples) / sr, 3)
            print(name, dur[name], 's', flush=True)
    json.dump(dict(voice=a.voice, speed=a.speed, sample_rate=sr, durations=dur), open(os.path.join(a.out, 'durations.json'), 'w'), indent=1)
    print('total speech', round(sum(dur.values()), 1), 's')


if __name__ == '__main__':
    main()
