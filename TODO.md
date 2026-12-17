# Meeting preparation

1. [ ] Create a concise PowerPoint answering one question — **Can UW3’s upstream `development` branch embed the entire Sumatra Slab2 surface in regional and global meshes?**

   Suggested five-slide outline

   1. **What counts as success?** Show a cross-section. Each slab triangle must be shared by two tetrahedra. Check geometry, boundary labels and mesh quality.
   2. **What does upstream provide?** Record the upstream commit and compare spherical meshing, local refinement, sheet embedding and quality repair with `feature/slab2-fault-surfaces`.
   3. **Is upstream sufficient?** Run the same 0.25° case on both branches. Show where each succeeds or fails and identify any untested steps.
   4. **What changes at full resolution?** Compare 0.25° and 0.05° results for both domains. Label each result by branch and show runtime, output size and cells below a scaled Jacobian of 0.01.
   5. **What should we decide?** Recommend which changes to propose upstream and whether to use 0.25° for routine testing.
