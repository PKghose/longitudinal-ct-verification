# Longitudinal CT verification

Research code for auditing retrieval, deferral, and use of prior images in longitudinal CT. The benchmark tests whether another candidate can supply sufficient evidence and whether a model changes its verdict when the comparison changes. This repository contains two small CT inputs and sampled outputs. Full datasets and model checkpoints are downloaded separately.

## Examples

| File | Contents |
| --- | --- |
| [Prior crop](examples/input/prior.png) and [current crop](examples/input/current.png) | Two grayscale inputs from one measured HCUCH CT comparison |
| [Case and predictions](examples/results/ct_pair.json) | Reference measurements and saved CNN/ViT predictions for this exact pair, including the duplicated-current control |
| [Retrieval results](examples/results/retrieval_baselines.csv) | All 18 configurations at one matched operating point in the DLS mixed challenge |
| [External results](examples/results/external_summary.json) | Aggregate results for the 76-pair HCUCH evaluation |

The sample shows saved results. It can be inspected without downloading the datasets or running inference.

## Installation and reproduction

```sh
python -m pip install -r requirements.txt
python verification/download.py --ct-only
python verification/selective_retrieval.py --ablations --out runs/selective
```

The retrieval sweep uses NumPy and the DLS annotations. For image experiments, install a compatible PyTorch build, then use the following entry points.

```sh
python verification/longitudinal_audit.py --fetch-images
python verification/run_longitudinal_models.py scoped
python verification/run_longitudinal_models.py measurement
```

For the external CT evaluation, place `eay131_v2_metadata.csv` and `nlst_16792855_locations.csv` under `verification/data/external/` using the links below. The archive inventory downloads reference metadata. The crop preparation downloads the CT and mask volumes needed for the evaluation.

```sh
python verification/external_archive_inventory.py
python verification/external_longitudinal.py
python verification/external_ct_pixels.py
python verification/evaluate_external_ct.py
```

The Gemma and MedGemma modes additionally require compatible GGUF model weights and a local llama.cpp server. See `python verification/run_longitudinal_models.py --help`.

## Data and model sources

- [Deep Longitudinal Study (DLS) code and annotations](https://github.com/JimmyCai91/DLT) and [DeepLesion CT source](https://nihcc.app.box.com/v/DeepLesion).
- [HCUCH RECIST CT images, masks, and measurements](https://zenodo.org/records/17788162). The bundled PNGs are CT crops adapted from this release. Credit to Roberto Rojas-Pizarro and colleagues. The source images and crop derivatives are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- [EAY131 v2 annotation metadata CSV](https://www.cancerimagingarchive.net/wp-content/uploads/Metadata_Report_EAY131_Tumor_Annotationsv2_2026-03-24.csv).
- [NLST longitudinal nodule location CSV](https://zenodo.org/records/16792855/files/nodule_location_globAttCRNN.csv?download=1) and [NLST imaging collection](https://www.cancerimagingarchive.net/collection/nlst/).
- [Gemma 3 4B IT](https://huggingface.co/google/gemma-3-4b-it) and [MedGemma 1.5 4B IT](https://huggingface.co/google/medgemma-1.5-4b-it).

## Interpretation

The retrieval stress tests use controlled candidate changes on shared DLS patients. The external CT experiment tests ordinary measured pairs. Independent external adjudication of both prior comparisons is still needed for the fixed-current growth endpoint.
