#!/usr/bin/env python3
"""Simple NumPy reference for one-step RNN/GRU/LSTM computations.
Reads a JSON file with a small problem and prints JSON result.
"""
import sys, json
import numpy as np

def rnn_one_step(x, w_ih, w_hh, b):
    # x: (inputSize,), w_ih: (inputSize, hiddenSize), w_hh: (hiddenSize, hiddenSize), b: (hiddenSize,)
    a = x.dot(w_ih) + b + np.zeros_like(b)
    h_prev = np.zeros(w_hh.shape[0])
    a += h_prev.dot(w_hh)
    h = np.tanh(a)
    return h

def main():
    path = sys.argv[1]
    data = json.load(open(path))
    mode = data.get('mode', 'rnn')
    x = np.array(data['x'], dtype=float)
    if mode == 'rnn':
        w_ih = np.array(data['w_ih'], dtype=float)
        w_hh = np.array(data['w_hh'], dtype=float)
        b = np.array(data['b'], dtype=float)
        out = rnn_one_step(x, w_ih, w_hh, b)
        print(json.dumps({'out': out.tolist()}))
    else:
        print(json.dumps({'error': 'mode not supported'}))

if __name__ == '__main__':
    main()
