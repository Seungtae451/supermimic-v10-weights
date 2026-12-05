"""Check policy.onnx against its PyTorch test vectors: python verify_onnx.py DIR [DIR ...]
Needs only numpy and onnxruntime."""
import sys
import numpy as np, onnxruntime as ort

for d in sys.argv[1:]:
    s = ort.InferenceSession(f"{d}/policy.onnx", providers=["CPUExecutionProvider"])
    ref = np.load(f"{d}/test_vectors.npz")
    names = [i.name for i in s.get_inputs()]
    out = np.concatenate([s.run(None, {n: ref[n][i:i + 1] for n in names})[0] for i in range(len(ref["actions"]))])
    err = float(np.abs(out - ref["actions"]).max())
    print(d, names, "max abs diff", err)
    assert err < 1e-4, err
