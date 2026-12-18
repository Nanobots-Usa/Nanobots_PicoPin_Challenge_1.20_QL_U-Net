# PicoPin
### PicoPin: Near-zero Bias, Sub-Pixel Atomic-Column Localization for Picometre Distance Measurement in Quintuple-Layer In₂Se₃

**Team Nanobots · Machine Learning for Microscopy Hackathon 3 · Challenge 1.20**
Oklahoma State University

**[Live app](https://picopin-nanobots-team.streamlit.app)** · **[Model file](model/PicoPin_Nanobots_v1_fp16.pt)** · **[Dataset](https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/main/1.%20Data%20Analysis%20%26%20Reconstruction/1.20_Accurate%20Interatomic%20Distance%20Measurement%20in%20STEM%20Images%20of%20Quintuple-Layer%20Materials)**

> **In one line:** PicoPin finds 100 % of atomic columns and places them to 1/8 of a pixel (1.23 pm). It measures the
> vdW gap without bias (−0.01 pm), where Atomap reads it 5.7 pm too wide.

PicoPin looks at a simulated microscope image of layered β-In₂Se₃ and returns the position of every atomic column
and the distances between them, including the gap between the layers.

## Results

150 simulated test images that were not used for training, 13,467 atomic columns:

| Method | Columns found | False columns | Mean error (MAE) | RMSE | Error of the mean vdW gap |
|---|---|---|---|---|---|
| **PicoPin ensemble** | **100 %** | **0** | **1.23 pm** | **1.56 pm** | **-0.01 pm** |
| U-Net ensemble (baseline, no offset head) | 100 % | 0 | 1.34 pm | 1.66 pm | +0.09 pm |
| Atomap, 2D Gaussian | 87.4 % | 205 | 7.65 pm | 10.53 pm | +5.73 pm |
| Atomap, centre of mass | 86.9 % | 282 | 13.84 pm | 16.70 pm | -0.20 pm* |

\* Correct on average only: single gaps are off by 11.3 pm on average, against 0.63 pm for PicoPin.

**Error of each distance, mean ± standard deviation (pm):**

| Distance | PicoPin ensemble | U-Net ensemble (baseline) | Atomap, 2D Gaussian | Atomap, centre of mass |
|---|---|---|---|---|
| In-plane | **-0.02 ± 0.86** | -0.01 ± 0.95 | +0.10 ± 8.81 | -0.04 ± 15.64 |
| Out-of-plane, outer Se to In | **+0.01 ± 0.73** | -0.04 ± 0.81 | -3.56 ± 8.95 | -0.47 ± 15.58 |
| Out-of-plane, In to middle Se | **+0.03 ± 0.78** | +0.04 ± 0.87 | +1.34 ± 10.86 | +0.83 ± 17.19 |
| vdW gap | **-0.01 ± 0.89** | +0.09 ± 0.97 | +5.73 ± 10.17 | -0.20 ± 15.11 |

1 pm (picometre) is 0.01 Å; one image pixel is 9.9 pm. Errors are for the columns each method found.
**Atomic columns within 0.8 Å of the image edge are not scored.** All tables are in [`results/`](results).

![Ground truth, Atomap and PicoPin on four test images](results/E5_method_comparison_side_by_side.png)

*Four test images. The PicoPin column shows a single model (seed 1), not the PicoPin ensemble, and "error" is the RMSE
of that image.*

## The problem

β-In₂Se₃ is built from sheets that are five atomic layers thick. The sheets are held together only weakly, across a
"van der Waals (vdW) gap". Small changes in these distances matter for the material's properties, so they have to be
measured very precisely. That is hard because the images are noisy, and the faint selenium atoms sit close to bright
indium atoms and blur into them.

## How it works

| Input | Process | Output |
|---|---|---|
| One STEM image and its pixel size | 1. Match the pixel size and brightness of the training images<br>2. The PicoPin ensemble (three trained U-Nets) marks where the atomic columns are and how far each centre is from the nearest pixel; their answers are averaged<br>3. Find the crystal layers and the vdW gaps from the positions | Table of atom positions and table of distances: within a layer, between layers, and across the vdW gap |

The baseline, the U-Net ensemble, is the same network without the second output ("how far from the nearest pixel").

## How to run it

You need Python 3.10 or newer. A graphics card is optional: without one, an image takes about 10 seconds.

```bash
pip install -r requirements.txt
python predict.py my_image.tif --pixel-size 0.099172
```

Replace `my_image.tif` with your image (`.tif`, `.png`, `.jpg` or `.npy`) and give its pixel size in angstrom. The
results are saved in the folder `picopin_output`:

- `my_image_positions.csv`: position of every column. `near_edge` = 1 marks columns within 0.8 Å of the edge.
- `my_image_distances.csv`: distance of every neighbour pair, as seen in the image (a projection).

If the program cannot identify the layers, it says so and gives no distances.

**Training and evaluation** are in [the notebook](PicoPin_Nanobots_Problem1.20_pipeline.ipynb), written for Google Colab
with a GPU. It needs the [Challenge 1.20 dataset](https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/main/1.%20Data%20Analysis%20%26%20Reconstruction/1.20_Accurate%20Interatomic%20Distance%20Measurement%20in%20STEM%20Images%20of%20Quintuple-Layer%20Materials), which is **not included** here.

## Demo app

**[Open the PicoPin app](https://picopin-nanobots-team.streamlit.app)**: nothing to install. If it is asleep, click the button to
wake it up.

The app marks the atoms in an image and shows the distances. To run it on your own computer:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Choose a sample or upload an image, then press **Find atoms**. The three samples are synthetic pictures that show how
the app works. They are not a test of accuracy: on the clean sample, the vdW gap reads about 4 pm too high. The results
above come from the 150 test images.

The app colours the atoms as In, outer Se or middle Se. The networks do not recognise elements: the type comes from the
atom's place in the five-layer sheet (Se, In, Se, In, Se), so it is right only for β-In₂Se₃.

## Is the score real?

| Check | Result |
|---|---|
| Same image in training and test? | No: 850 training and validation images, 150 test images, none shared |
| Very similar images? | No near-copies found; the test images most similar to training ones did not score better |
| Were settings tuned on the test images? | We found no sign of it. Training was stopped using 141 separate validation images, and Atomap was tuned on 20 training images. The test images were scored more than once during the project |
| Does the published model give these numbers? | Yes: `predict.py` was run on all 150 test images and gave 1.23 pm and 1.56 pm |
| Are layers found without labels? | Yes: on all 150 test images, every pair was given the right type (within a layer, between layers, vdW gap) |

## Limitations

- **Simulated β-In₂Se₃ images only**, all made from one crystal model with five thicknesses, seen from one direction
  ([100]). We have not shown that PicoPin works on real images or on other materials.
- Columns within 0.8 Å of the edge are less reliable and are not part of the score.
- `predict.py` finds positions and layers but does not name the element of each column.
- The model file stores 1.26 pm and 1.59 pm as its test result. Those are averages of the three *single* models. The PicoPin
  ensemble, used here, gives 1.23 pm and 1.56 pm.
- The saved E1 table in the notebook used an older way of averaging (see the note there). The tables in `results/` are
  correct.

## Repository structure

```
README.md                                     this file
predict.py                                    run PicoPin on one image
QL_unet.py                                    network, training, prediction and scoring
make_split.py                                 splits the dataset into training and test images
metrics_dashboard.py                          extra figure, used by the notebook
PicoPin_Nanobots_Problem1.20_pipeline.ipynb   the full pipeline with its saved outputs
model/PicoPin_Nanobots_v1_fp16.pt             the PicoPin ensemble in one file (47 MB)
results/                                      final tables and figure
    D2_*   Atomap settings                    E2_*   all scores and distance errors
    E3_*   distances and lattice parameters   E4_*   PicoPin single models, with confidence intervals
    E5_*   the figure above
app.py, .streamlit/                           the demo app and its settings
samples/                                      synthetic pictures for the demo app
requirements.txt                              Python packages
THIRD_PARTY_LICENSE.txt                       license of the code that QL_unet.py is based on
```

## Credits

- **Dataset:** [simulated STEM images of β-In₂Se₃](https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/main/1.%20Data%20Analysis%20%26%20Reconstruction/1.20_Accurate%20Interatomic%20Distance%20Measurement%20in%20STEM%20Images%20of%20Quintuple-Layer%20Materials), Machine Learning for Microscopy Hackathon 3,
  Challenge 1.20.
- **Starting code:** `QL_unet.py` is adapted from the Challenge 1.20 example `STO_unet.py`. The changes are listed at the top of the file.
  `STO_unet.py` is under the MIT License, © 2026 Kalinin Group at UT Knoxville (see `THIRD_PARTY_LICENSE.txt`).
- **Atomap**, used for comparison: M. Nord et al., *Advanced Structural and Chemical Imaging* 3, 9 (2017),
  [doi:10.1186/s40679-017-0042-5](https://doi.org/10.1186/s40679-017-0042-5).
- **AI assistance:** Claude was used for code review, cleanup and documentation, and to write `predict.py` and the demo app.

## Team

## Team

**Team Nanobots**, Oklahoma State University

| Name | Role |
|---|---|
| Vikas Reddy Paduri | Team member |
| Ramji Subedi | Team member |
| Sasidhar Dimmiti | Team member |
| Kleo Pulin | Team member |
| Naba Batuel | Team member |
| Karishma Begum | Research Associate, site coordinator |
| Dr. Ritesh Sachan | Principal Investigator |

## Contact

Interested in PicoPin, in using it on your own images, or in working with us? We would be glad to hear from you:

- **Dr. Ritesh Sachan**, Oklahoma State University: [rsachan@okstate.edu](mailto:rsachan@okstate.edu)
- **Vikas Reddy Paduri**: [vpaduri@okstate.edu](mailto:vpaduri@okstate.edu)

You can also [open an issue](../../issues) in this repository.