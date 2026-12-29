import streamlit as st
import numpy as np
from PIL import Image
import os

st.set_page_config(page_title='Federated Learning Digit Classifier', layout='centered')
st.title('Federated Learning Digit Classifier')
st.write('MNIST handwritten digit recognition. The federated model was trained by '
         '20 simulated clients using FedAvg without sharing raw data. '
         'Upload a digit image (white digit on black, or black on white) and compare '
         'the centralized and federated models.')

BASE = os.path.dirname(os.path.abspath(__file__))
MODELS = {
    'Centralized (97.64%)': 'model_centralized.npz',
    'FedAvg IID (96.13%)': 'model_fedavg_iid.npz',
    'FedAvg non-IID (95.37%)': 'model_fedavg_noniid.npz',
    'FedAvg non-IID, 5 local epochs (96.53%)': 'model_fedavg_noniid_localep5.npz',
}

@st.cache_resource
def load_model(fname):
    path = os.path.join(BASE, fname)
    if not os.path.exists(path):
        path = os.path.join(BASE, '..', 'models', fname)
    d = np.load(path)
    return {k: d[k] for k in d.files}

def predict(params, x):
    h = np.maximum(0, x @ params['W1'] + params['b1'])
    z = h @ params['W2'] + params['b2']
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()

def preprocess(img):
    # Convert an uploaded photo into MNIST-style input: white digit on black,
    # cropped to the digit, centred in a 28x28 frame. Without the crop, a
    # normal photo with margins shrinks the digit and accuracy collapses.
    arr = np.asarray(img.convert('L')).astype(np.float32) / 255.0
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    if border.mean() > 0.5:  # black digit on white background -> invert
        arr = 1.0 - arr
    mask = arr > 0.2
    if not mask.any():
        return np.zeros((28, 28), dtype=np.float32)
    ys, xs = np.where(mask)
    crop = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    side = max(h, w)
    square = np.zeros((side, side), dtype=np.float32)
    square[(side - h) // 2:(side - h) // 2 + h,
           (side - w) // 2:(side - w) // 2 + w] = crop
    small = np.asarray(
        Image.fromarray((square * 255).astype(np.uint8)).resize((20, 20), Image.LANCZOS)
    ).astype(np.float32) / 255.0
    canvas = np.zeros((28, 28), dtype=np.float32)
    canvas[4:24, 4:24] = small
    total = canvas.sum()
    if total > 0:  # centre by centre of mass, like MNIST
        cy = (canvas.sum(1) * np.arange(28)).sum() / total
        cx = (canvas.sum(0) * np.arange(28)).sum() / total
        canvas = np.roll(canvas, (int(round(14 - cy)), int(round(14 - cx))), axis=(0, 1))
    return canvas

uploaded = st.file_uploader('Upload a digit image', type=['png', 'jpg', 'jpeg'])
if uploaded:
    arr = preprocess(Image.open(uploaded))
    st.image((arr * 255).astype(np.uint8), caption='Processed 28x28 input', width=140)
    x = arr.reshape(1, 784)
    for name, fname in MODELS.items():
        probs = predict(load_model(fname), x)[0]
        st.write(f'**{name}** -> predicted digit **{int(probs.argmax())}** '
                 f'(confidence {probs.max()*100:.1f}%)')
        st.bar_chart({str(i): float(probs[i]) for i in range(10)})

st.subheader('Experiment results')
st.write('Centralized 97.64% | FedAvg IID 96.13% | FedAvg non-IID 95.37% | '
         'Local-only non-IID 67.41%. Eight-bit update quantization reduced upload '
         'traffic by 75% (244.2 MB to 61.1 MB) with no accuracy loss.')
st.caption('Daniyal Asghar (53731) and Daniyal Saeed (53937), '
           'Faculty of Computing, Riphah International University, Islamabad.')
