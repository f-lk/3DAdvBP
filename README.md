# 3DAdvBP

[Paper](https://doi.org/10.1016/j.ins.2026.123251)

**3DAdvBP: Suppressing 3D shape adversarial perturbation by introducing benign perturbation**

Linkun Fan, Jiafeng Yan, Yulin Zheng, Yaheng Li, Fazhi He and Lei Zhang

*Information Sciences* 741 (2026), 123251

Evaluate **PointNet, PointNet++ (SSG), DGCNN or PCT** with and without 3DAdvBP. The default is **PointNet on ModelNet40**. Use `--model` and `--dataset` to switch experiments. The same switches work with `build_centroids.py`.

## Quick start

The tested environment uses Python 3.10.19, PyTorch 2.7.0, NumPy 2.1.2 and Open3D 0.19.0. The tests use synthetic inputs. Real evaluations require data and the selected dataset's weights.

```bash
conda create -n YJF python=3.10 -y  # skip if the environment already exists
conda activate YJF
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v

# Clean baselines
python evaluate.py
python evaluate.py --model pointnet2 --dataset MN10
python evaluate.py --model dgcnn --dataset SN16
python evaluate.py --model pct --dataset MN40

# Short defense check on precomputed IFGM clouds
python evaluate.py --model dgcnn --dataset MN40 --attack IFGM --defend --limit 2 --iterations 2

# Full defense run on the chosen input
python evaluate.py --model pointnet --dataset MN10 --attack IFGM --defend --output outputs/MN10-IFGM.npz
```

Use `--device cpu` to force CPU execution. CUDA is used when available. All relative paths resolve from the repository root, including when launching the scripts from another directory.

## Data and weights

Source archives exclude datasets and checkpoints. Extract the corresponding `3DAdvBP-<dataset>-weights.zip` at the repository root. Each archive includes the classifiers, voting networks and four sets of class centroids. The baseline needs only the selected classifier's weights and an input NPZ.

| Dataset | Test input | Training input for rebuilding centroids | Weights |
| --- | --- | --- | --- |
| `MN40` ModelNet40 | `data/clean.npz` | `data/train.npz` | `checkpoints/MN40/` |
| `MN10` ModelNet10 | `data/MN10/clean.npz` | `data/MN10/train.npz` | `checkpoints/MN10/` |
| `SN16` ShapeNet16 | `data/SN16/clean.npz` | `data/SN16/train.npz` | `checkpoints/SN16/` |

| Model | `--model` | Checkpoint | Centroids |
| --- | --- | --- | --- |
| PointNet | `pointnet` | `pointnet.pt` | `centroids.pt` |
| PointNet++ SSG | `pointnet2` | `ssg.pt` | `centroids_ssg.pt` |
| DGCNN | `dgcnn` | `dgcnn.pt` | `centroids_dgcnn.pt` |
| PCT | `pct` | `pct.pt` | `centroids_pct.pt` |

- Use `--input` to supply an explicit NPZ, or `--attack` to select existing point clouds. The latter looks for `data/<dataset>/<model>/<attack>.npz`, with `ssg` as the PointNet++ folder. The original MN40 PointNet path remains `data/<attack>.npz`. For example, `--dataset MN40 --model pointnet2 --attack IFGM` selects `data/MN40/ssg/IFGM.npz`.
- The original experiments contain 13 adversarial splits for all four MN40 classifiers and for PointNet on MN10 and SN16. For other combinations, supply matching examples via `--input`. Missing inputs produce an error, with no fallback to another model's examples.
- The accepted NPZ keys are `data/label`, `adv_points/ori_labels` or `test_pc/test_label`. Use XYZ first in `[B,N,C]` and zero-based class IDs in `[B]` or `[B,1]`. Extra channels are dropped. The loader preserves scale and point order. The defense requires at least 512 points per cloud.
- Model files are plain PyTorch state dictionaries without the `module.` prefix. The MN10 and SN16 PCT and CurveNet exports keep the first 10 or 16 rows of their original 40-output classification heads. PointConv in those two detector pools uses 30-neighbor normals from Open3D. The MN10 PointConT weights come from the separate ModelNet10 training checkpoint.
- Rebuild the corresponding centroids after replacing a classifier. Use clean training examples covering all classes. The local training splits have 9,843, 3,991 and 12,137 clouds for MN40, MN10 and SN16. Each training cloud has 1,024 FPS samples centered and scaled to unit maximum radius.

```bash
python build_centroids.py --model pct --dataset MN40 --batch-size 32
```

The optional `--output` archive contains labels, baseline predictions and JSON settings. A defense run adds restored XYZ in `data`, detector `votes`, the retained mode count `cutoff`, and predictions `filtered`, `guide` and `defended`.

## Method and implementation choices

1. **Dynamic graph filtering** selects the largest cutoff with the fewest outliers for each cloud. The symmetric graph uses nine other neighbors. Outliers exceed the mean four-neighbor squared distance by three standard deviations. The search starts with all modes, decreases by 50 and ends at 100. Change these settings with `--step` and `--minimum`.
2. **Detector voting** excludes the evaluated classifier from the pool. The default order is PointNet, PointNet++ MSG, PointNet++ SSG, DGCNN, PointConT, PointConv, PCT and CurveNet. Each remaining model has one vote. The first detector among tied winners breaks the tie.
3. **Benign perturbation** moves the filtered cloud toward the voted class centroid in the evaluated classifier's 256-dimensional penultimate layer. The optimizer uses normalized gradients, a decaying curvature penalty and a per-cloud L2 projection. Defaults are 50 steps, a step factor of 0.08 and a radius of 0.8. Evaluation labels are used only to score predictions.

This release reconstructs the centroid objective from Eqs. 4–6. The working IFDT scripts used a logit-margin objective and had a single detector enabled for debugging. To exercise that variant without centroids, run

```bash
python evaluate.py --input data/IFGM.npz --defend --detectors msg --objective margin
```

The graph filter uses ordered eigenvectors of a symmetric Laplacian. Neighborhoods and PCA normals use PyTorch. The cutoff schedule, sampling and numerical details can affect results. Use the same batch size, device and seed when comparing runs. See [the implementation](advbp/defense.py) and `python evaluate.py --help` for details.

## Clean accuracy

Full test splits, CUDA, `--batch-size 32 --seed 4`, without defense. MN40 and MN10 retain the original clean XYZ. SN16 clean XYZ is centered and scaled to unit maximum radius before saving the NPZ.

| Model | MN40 (2,468) | MN10 (908) | SN16 (2,874) |
| --- | ---: | ---: | ---: |
| PointNet | 88.98% | 91.63% | 98.85% |
| PointNet++ SSG | 91.41% | 94.27% | 99.23% |
| DGCNN | 92.26% | 94.05% | 99.06% |
| PCT | 92.06% | 92.18% | 98.85% |

These are local measurements with the supplied checkpoints. The defense was verified on small subsets. Full paper defense results have not been reproduced with this refactor.

## Acknowledgments and citation

The classifier implementations adapt the IFDT model files. Included upstream license notices cover [PointNet and PointNet++](licenses/pointnet.txt), [DGCNN](licenses/dgcnn.txt), [PointConv](licenses/pointconv.txt), [PCT](licenses/pct.txt) and [CurveNet](licenses/curvenet.txt). The compact PointConT inference module follows the checkpoint architecture of Yahui Liu and collaborators. Data and model weights have separate terms.

```bibtex
@article{fan2026advbp,
  title = {{3DAdvBP}: Suppressing {3D} shape adversarial perturbation by introducing benign perturbation},
  author = {Fan, Linkun and Yan, Jiafeng and Zheng, Yulin and Li, Yaheng and He, Fazhi and Zhang, Lei},
  journal = {Information Sciences},
  volume = {741},
  pages = {123251},
  year = {2026},
  doi = {10.1016/j.ins.2026.123251}
}
```
