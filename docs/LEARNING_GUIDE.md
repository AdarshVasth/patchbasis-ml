# Learn PatchBasis

1. **Look at the four panels.** Compare clean reference, noisy observation, PCA reconstruction and blur on the same scene. The clean reference is available only for evaluation; it never enters `restore`.
2. **Trace patch coordinates.** A 64×64 image has an 8×8 grid of nonoverlapping patches. Each 8×8 patch becomes a 64-feature row. The coordinate test checks the first, next-horizontal and next-vertical patches before reconstructing the full array.
3. **Read the fit boundary.** PCA sees 2,048 clean patches from seeds 0–31. Held-out scene seeds start at 1000. The fit spy verifies the exact training array and confirms comparisons/evaluation do not refit.
4. **Connect linear algebra to behavior.** PCA learns orthonormal directions ordered by clean-patch variance. Projecting onto fewer directions discards variation that may contain noise, but may also contain edges and texture.
5. **Try 64 components.** The full basis reconstructs the noisy input, not the clean reference. That is an important test of the reconstruction formula and explains why retaining more information is not always better for denoising.
6. **Read both metrics and the baseline.** MSE measures squared error; PSNR is its logarithmic expression for fixed range. Blur wins this fixed benchmark. A learned method does not automatically outperform a simpler method.

## Internship discussion prompts

- Why is this ML? The patch mean and basis directions are fitted from data rather than specified as a fixed spatial kernel.
- Is the algorithm supervised? PCA fitting is unsupervised, but this denoising experiment assumes access to clean training images. Test quality uses clean references separately.
- Why can blocks be visible? Patches are reconstructed independently with no overlap blending, so adjacent estimates need not agree at their boundaries.
- Is explained variance a quality score? No: it measures retained clean-training variation, not test reconstruction error.
- Can the model recover missing true detail? No guarantee; projection can suppress detail and it does not infer factual content.
- Why test decoded PNG pixels? The download uses quantized 8-bit values, while the metrics use float images.

## Small extensions

Reserve development and final test seeds before tuning. Compare overlapping-patch averaging, patch-mean normalization or a different blur scale. Add a new synthetic texture family and report failures as well as gains. These are suggestions, not implemented or verified results.
