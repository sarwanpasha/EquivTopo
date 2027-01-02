# What enclosure on a section says about enclosure in the volume

Cells are points of a Poisson process; a cell is a wall cell (epithelium) with probability p, independently. Two non-wall cells are linked when
they are Delaunay neighbours. A non-wall cell is enclosed when its cluster of linked non-wall cells is finite.

Fact 1 (plane). Non-wall cells percolate in the plane iff 1-p > 1/2 (critical probability 1/2: Bollobas and Riordan).
For p > 1/2 every non-wall cell on a planar Poisson-Delaunay graph is enclosed almost surely.
Fact 2 (space). In three dimensions the critical probability is strictly smaller; the published numerical value for the Poisson-Voronoi tessellation is 0.1453 (Jerauld et al. 1984; value as tabulated in arXiv 1702.00049).
For p < 0.855 an infinite non-wall cluster exists, so a positive share of non-wall cells is not enclosed.

Consequence (section illusion, random mixing). For 1/2 < p < 0.855 a section shows enclosed cells only, yet a positive share of them is connected in
the volume. Simulation (examples/section3d_sim.py): at p = 0.7 only 1.4% of the cells that look enclosed are sealed.

Caveats. (i) A slab of finite thickness projected on a plane is used for a section, not an exact planar process. (ii) Independence fails in tissue: with
nests the sealed share is 0.27 to 0.42 in simulation, so random mixing is a limiting case, not a model of tumours. (iii) Real fields are finite.
