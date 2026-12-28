#!/bin/bash
#SBATCH -J equivTopo_stats
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gg
#SBATCH -N 1 -n 1
#SBATCH --cpus-per-task=144
#SBATCH -t 00:30:00
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
cd $HOME/EquivTopo
mkdir -p /path/to/EquivTopo_work/analysis
./py -c "import pandas; pandas.set_option('display.width', 250); pandas.set_option('display.max_rows', 500); exec(open('stats.py').read())"
cp /path/to/EquivTopo_work/analysis/*.csv $HOME/EquivTopo/analysis_out/ 2>/dev/null
echo STATS_DONE
