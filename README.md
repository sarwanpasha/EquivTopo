# EquivTopo

Code for **LTopo**, a learnable, cell-type-aware topological readout for cell graphs built from H&E nuclei, and for the
analysis of **epithelial rings**: closed loops of epithelial cells in the Delaunay complex of a tissue tile, described
by the cells they enclose.

The repository has three parts.

| Part | What it does | Main files (`src/`) |
|---|---|---|
| Method | E(2)-invariant message passing on a typed cell graph; a network predicts lower-star filtrations on the Delaunay complex; persistence pairs (H0, H1) are read out with a PersLay-style set network. Controls: capacity-matched, geometry-only, untyped persistence. | `model.py`, `ltopo.py`, `train.py`, `build.py`, `synring.py` |
| Foundation-model fusion | Combines patch embeddings of a pathology foundation model (Phikon / Phikon-v2) with the cell graph and the topological readout. | `fm_extract.py`, `fm_train.py`, `fm_summ.py`, `patient_fm_topo.py` |
| Epithelial rings | Fixed (not learned) ring features per tile and patient, association with immune subtype, RNA signatures and outcome, and analyses on external cohorts. | `tcga_topofeat.py`, `hole_fill.py`, `holes_assoc.py`, `ortho_assoc.py`, `surv_assoc.py`, `meta.py`, `orion_*.py`, `surgen_*.py`, `cscc_*.py` |

## Install

```bash
git clone https://github.com/sarwanpasha/EquivTopo.git
cd EquivTopo
pip install -r requirements.txt          # the minimal example needs only numpy and scipy
```

Python 3.10 or newer. `torch` and `torch_geometric` are needed for the learned models only; `gudhi` computes persistence.

## Minimal working example

Runs on a CPU in a few seconds, with no downloads:

```bash
python examples/minimal_example.py
```

It builds one synthetic 512 x 512 um tile with nine epithelial "glands" (four enclosing a lymphocyte, three enclosing
a stromal cell, two solid nests) on a background of stroma and scattered lymphocytes, and runs the same functions that
are used on real tiles. Expected output:

```
cells 573 (epithelial 162), edges 1471, triangles 859
epithelial rings found: 7   (planted: 7 = 4 with a lymphocyte + 3 with a stromal cell; 2 solid nests give none)
  rings containing a lymphocyte : 4   -> 2.47 per 100 epithelial cells
  single-lymphocyte rings       : 4
  single-stromal-cell rings     : 3
OK
```

With `gudhi` installed it also checks that the number of rings equals the number of H1 classes of the epithelial
indicator filtration that are born at 0 and die at 1, which is the persistent-homology definition of a ring.

## What an epithelial ring is

Nuclei of a tile are joined by their Delaunay triangulation, keeping edges of at most 40 um. Let the epithelial
sub-complex consist of the simplices whose vertices are all epithelial. A ring is a connected region of the remaining
triangles that is completely bounded by epithelial edges (`hole_fill.regions`). Each ring is described by the cell
types inside it; the main feature is the number of rings that contain a lymphocyte per 100 epithelial cells.

## Reproducing the pipeline

All scripts read and write under one working directory. Replace the placeholder `/path/to/EquivTopo_work` (and
`/path/to/scratch` for raw slides) with your own paths, for example:

```bash
grep -rl '/path/to/EquivTopo_work' src slurm | xargs sed -i 's#/path/to/EquivTopo_work#/your/work/dir#g'
```

The Slurm files in `slurm/` are templates; set your own account (`YOUR_ALLOCATION`) and partition.

1. **Nuclei.** Tiles are cut at 0.5 um/px (1024 px = 512 um, 12 per slide, `tcga_tiles`-style scripts and
   `surgen_tiles*.py`, `cscc_tiles.py`), nuclei are segmented and typed with HoVer-NeXt (Lizard classes), and
   converted to one `.npz` per tile with centroid positions and classes.
2. **Graphs and learned models.** `python src/build.py --dataset <name>` builds graph caches and group-aware splits;
   `python src/train.py --dataset <name> --task graph --variant ltopo --seed 0` trains one configuration and writes one
   JSON. Variants: `ltopo`, `ltopo_type`, `ltopo_geo`, `topo`, `cap`, `geo`, `dh`, `equiv`, `gat`.
   `python src/synring.py` generates the synthetic ring benchmark in which only the arrangement of cell types differs
   between classes.
3. **Foundation-model fusion.** `fm_extract.py` writes patch embeddings; `fm_train.py` trains the fusion variants;
   `fm_summ.py` selects the learning rate on validation data and runs paired tests over seeds.
4. **Ring analysis.** `tcga_topofeat.py` and `hole_fill.py` compute tile-level ring features; `holes_assoc.py` fits the
   adjusted logistic models (immune subtype C2 vs C1) with a site-based discovery/validation split; `ortho_assoc.py`
   correlates ring density with bulk RNA immune signatures; `surv_assoc.py` fits Cox models; `meta.py` pools cohorts
   with a random-effects model.
5. **External cohorts.** `orion_prep.py`, `orion_analysis.py`, `orion_check.py` (same-section immunofluorescence);
   `surgen_tiles_remote.py` and `surgen_assoc.py` (five-year survival; the tiler reads only the needed byte ranges of
   each remote CZI file); `cscc_tiles.py` and `cscc_assoc.py` (response to anti-PD-1).

Model selection uses validation data only; test sets are evaluated once at the selected checkpoint.

## Data

All data are public: BACH, BRACS, PanNuke, Lizard, TCGA (COAD/READ, STAD, ESCA, PAAD, UCEC) diagnostic slides with
clinical data from cBioPortal, Orion-CRC, SurGen SR386 (BioImage Archive S-BIAD1285) and the Histo-Miner cutaneous
squamous cell carcinoma cohort (Zenodo 13986860). No data are redistributed here; please follow each source's licence.

## Layout

```
src/            Python modules and scripts (run from inside src/ or add it to PYTHONPATH)
slurm/          Slurm job templates and small driver scripts (downloads, tiling, segmentation, training, analysis)
prereg/         analysis plans written, with a time stamp, before the corresponding data were processed
results_text/   plain-text outputs of the summary and association scripts
examples/       minimal_example.py
```

Further scripts in `src/`: `hact.py`, `hact_lt.py` (HACT-Net baseline with and without a topology branch), `stats.py`,
`run_pack.py` (runs many training configurations on one node), `interp.py`, `cycles_fig.py`, and per-dataset parsers.
The `stad_*` scripts are the gastric-cancer copies of the `tcga_*` scripts; `slurm/newcohort.sh` derives the same set
for any other TCGA cohort.

## License

MIT, see `LICENSE`.
