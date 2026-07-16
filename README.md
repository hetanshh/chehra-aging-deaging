# Face Aging with SAM (Style-based Age Manipulation)

This project performs realistic face aging and de-aging on a single input photo using [SAM](https://github.com/yuval-alaluf/SAM), a StyleGAN-based age transformation model. Given one face image, the model generates a sequence of outputs showing the same person at different target ages (0–100).

## How it works

1. **Face detection & alignment** — the input image is aligned using a 68-point facial landmark predictor (dlib), which crops and normalizes the face for the model.
2. **Age transformation** — the aligned face is passed through SAM's pretrained StyleGAN-based encoder (`pSp`), conditioned on a target age channel, to generate an aged/de-aged version of the face.
3. **Output** — the notebook produces a grid of results across ages `[0, 10, 20, ..., 100]`.

## Setup (Google Colab)

This project is designed to run in Google Colab with a GPU runtime.

1. Open the notebook and set **Runtime → Change runtime type → GPU**.
2. Run the cells in order. The notebook will automatically:
   - Clone the SAM repository
   - Install dependencies (`gdown`, `ftfy`, `regex`, `tqdm`, CLIP)
   - Download the pretrained SAM checkpoint (`sam_ffhq_aging.pt`, ~2.3GB)
   - Download the dlib 68-point facial landmark predictor (~99MB)
3. Upload a clear, front-facing photo when prompted.
4. Run the remaining cells to generate the aged/de-aged results.

## Requirements

See `requirements.txt`. Note that `dlib` and `torch` with CUDA support are best installed in a GPU-enabled Colab environment rather than locally.

## Notes

- Pretrained model weights and the dlib landmark file are **not included in this repository** due to their size (GitHub has a 100MB file limit). They are downloaded automatically when the notebook runs.
- Best results come from clear, front-facing, well-lit photos.

## Credits

- [SAM: Only a Matter of Style — Age Transformation Using a Style-Based Regression Model](https://github.com/yuval-alaluf/SAM) (Alaluf et al.)
- dlib 68-point facial landmark predictor

## Sample Results

*(Add before/after images here once generated — see `samples/` folder)*
