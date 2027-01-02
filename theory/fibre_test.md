# Enclosure beyond pairwise organisation: an exact test

Setting. Fixed cell positions, Delaunay graph G=(V,E) with edges up to r. Labels c: V -> {1..K}. N(c) = type counts,
C(c) = type-by-type edge counts. Fibre F(c) = {c' : N(c')=N(c), C(c')=C(c)}.

Pairwise null P: p(c) = g(N(c), C(c)) for some function g. This contains every homogeneous Potts model on G with arbitrary fields and
arbitrary symmetric type-by-type couplings, complete random labelling, and every mixture of these over couplings.

Lemma 1 (conditional uniformity). Under any p in P, c given F is uniform on F. Proof: p is constant on F.

Lemma 2 (moves). Let i,j be non-adjacent, c_i != c_j, with equal neighbour-type histograms h_i = h_j. Exchanging c_i and c_j keeps N and C.
Proof: with a=c_i, b=c_j, the edges at i contribute histogram h_i to row a before and to row b after; those at j contribute h_j to row b before
and to row a after. No edge joins i and j, and all other edges are unchanged, so the net change is zero when h_i = h_j.
A common neighbour q of i and j contributes edges (a,c_q) and (b,c_q) both before and after.
The move is its own inverse: histograms of i and j are unaffected because i,j are non-adjacent. Proposing (i,j) uniformly is therefore
symmetric, and the chain is reversible for the uniform law on F.

Theorem (exactness; the argument is Besag & Clifford 1989). Run s steps from the observed c to a hidden state x, then M independent
runs of s steps from x giving c^1..c^M. Under any p in P, (c, c^1, ..., c^M) is exchangeable. For any statistic T, the rank p-value
(1 + #{T(c^m) >= T(c)})/(M+1) is valid at every sample size, and the pooled z score has mean exactly zero.
Proof: by Lemma 1 c is uniform on F; by reversibility (c,x) and (x,c) have the same law, so given x the observed c is one more
independent draw from the same s-step kernel. No irreducibility or mixing is used; poor mixing costs power, never validity.

Consequence. A rejection for T = number of regions completely walled by type A that contain type B cannot be produced by any
composition and any set of pairwise affinities entering through N and C. It is evidence of organisation that no pairwise contact
analysis on the same graph can represent.

What is not covered. Affinities that vary across the tissue (for example tumour nests and stroma with different couplings),
interactions beyond r, cell-type errors that depend on the neighbourhood, and the choice of r. A spatially varying
pairwise model can be rejected, so a rejection is not by itself proof of active wall formation.

## Prior work

Bhate et al. (Cell Systems 2022, "Tissue schematics") already test higher-order motifs against a null that swaps labels only between vertices whose neighbours carry the same labels, sampled by MCMC. Our test uses the same swap rule on single cells instead of cellular-neighbourhood instances, so the swap rule is not a new contribution.
