# Slab2 input

Use the Slab2 March 2018 Sumatra depth file
`Slab2_TXT/sum_slab2_dep_02.23.18.xyz`. Pass its path directly to the
examples. No copy into this directory is required. Local data files here
are ignored by Git.

The reader expects three comma-separated numeric columns without a header.
Longitude and latitude are in degrees. The third column is signed depth
in kilometres, negative below the surface. Rows containing NaN or infinity
are discarded. The reader changes the sign to give positive depth downward.
Do not supply an already positive-down file without adjusting the convention.

The coordinate conversion uses a spherical Earth with radius 6,371 km.
The surface has unit radius and depth reduces the radius by depth / 6,371.
Longitude zero points along +X, 90°E along +Y and the north pole along +Z.
