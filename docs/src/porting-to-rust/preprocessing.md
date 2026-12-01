# Preprocessing: From PDF Bytes to Model-Ready Tensors

This is the step most new-to-ML-porting Rust developers underestimate: the
model does not take "an image." It takes a very specific, very exact
numerical tensor, and getting even one normalization constant wrong produces
output that is subtly, confusingly wrong rather than obviously broken. This
section walks through **two distinct stages** — don't conflate them, because
they solve different problems and use different crates:

1. **Page rasterization**: PDF (or other document) bytes → one RGB raster
   image per page. This is what `oxr/utils/pdf.py` does today (see
   [Document → Images → Model → Parsed Result](../architecture/document-to-model-flow.md)).
2. **Model-specific image preprocessing**: one RGB raster image → the
   `pixel_values`/`grid_thw` tensors the SigLIP2-NaViT vision tower expects.
   This is `OXRVisualTokenizer.preprocess()` in `modeling_oxr.py`, and it is
   the part you must replicate **exactly** — SigLIP2's own preprocessing,
   not a generic "resize and normalize image for a CNN" recipe.

## Stage 1 — PDF rasterization

The Python pipeline renders each page at a fixed DPI via `sopdf`
(a PDFium binding), crops/transforms with OpenCV, and always produces plain
RGB raster images before anything model-specific happens — rasterization
itself has nothing to do with OXR's model.

In Rust, `pdfium-render` is the direct equivalent — it's a safe binding over
the same underlying PDFium library (Google's PDF rendering engine, also
what Chrome uses), so you get pixel-for-pixel-equivalent rasterization to
what the Python side already produces:

```rust
use pdfium_render::prelude::*;

pub fn rasterize_pdf(bytes: &[u8], dpi: f32) -> anyhow::Result<Vec<image::RgbImage>> {
    let pdfium = Pdfium::default();
    let document = pdfium.load_pdf_from_byte_slice(bytes, None)?;
    let render_config = PdfRenderConfig::new().scale_page_by_dpi(dpi);

    document
        .pages()
        .iter()
        .map(|page| {
            let bitmap = page.render_with_config(&render_config)?;
            Ok(bitmap.as_image().to_rgb8())
        })
        .collect()
}
```

Image-format inputs (PNG/JPEG straight into the pipeline, no PDF step) just
skip this stage entirely and go through `image::open(path)?.to_rgb8()`.

## Stage 2 — SigLIP2-NaViT's own preprocessing

This is the part worth being careful and explicit about, because it has
**two layers**, both confirmed directly from `modeling_oxr.py` and
`preprocessor_config.json`:

### 2a. Smart resize to a patch-aligned, variable resolution

Unlike a plain CNN encoder that always resizes to one fixed square, NaViT
keeps the image's native aspect ratio and only resizes enough to make both
dimensions divisible by `patch_size * hidden_stride` (`16 * 2 = 32` here),
while keeping the total pixel count inside a `[min_pixels, max_pixels]`
budget (defaults `448×448` to `1344×1792`, in OXR's `preprocess_inputs`).
This is literally the `smart_resize` function from Qwen2-VL, reused as-is:

```rust
/// Mirrors `OXRVisualTokenizer.smart_resize` exactly.
pub fn smart_resize(
    height: u32, width: u32, factor: u32, min_pixels: u32, max_pixels: u32,
) -> (u32, u32) {
    let (mut height, mut width) = (height as f64, width as f64);
    let factor_f = factor as f64;

    if height < factor_f || width < factor_f {
        if height < width {
            width = (factor_f / height * width).round();
            height = factor_f;
        } else {
            height = (factor_f / width * height).round();
            width = factor_f;
        }
    } else if height.max(width) / height.min(width) > 200.0 {
        if height > width { height = 200.0 * width } else { width = 200.0 * height }
    }

    let mut h_bar = (height / factor_f).round() * factor_f;
    let mut w_bar = (width / factor_f).round() * factor_f;

    if h_bar * w_bar > max_pixels as f64 {
        let beta = ((height * width) / max_pixels as f64).sqrt();
        h_bar = (height / beta / factor_f).floor() * factor_f;
        w_bar = (width / beta / factor_f).floor() * factor_f;
    } else if h_bar * w_bar < min_pixels as f64 {
        let beta = (min_pixels as f64 / (height * width)).sqrt();
        h_bar = (height * beta / factor_f).ceil() * factor_f;
        w_bar = (width * beta / factor_f).ceil() * factor_f;
    }
    (h_bar as u32, w_bar as u32)
}
```

**Why this matters, concretely:** get the resize target wrong by even one
patch-row and every downstream tensor shape (`grid_thw`, positional
embeddings, windowed-attention sequence boundaries) is wrong too — this is
the single highest-leverage function to unit-test against the Python
reference (feed the same `(height, width)` pairs into both and assert
identical output) before touching anything else.

### 2b. SigLIP-style normalization (confirmed from `preprocessor_config.json`)

After resizing: convert to RGB, rescale `u8` `[0,255]` to `f32` `[0,1]`
(`1/255`), then normalize with `mean = [0.5, 0.5, 0.5]`,
`std = [0.5, 0.5, 0.5]`, using bilinear resampling. These numbers aren't
ImageNet's familiar `[0.485, 0.456, 0.406]`/`[0.229, 0.224, 0.225]` —
SigLIP intentionally uses a flat `0.5`/`0.5` so pixel values map linearly
onto `[-1, 1]`. Use **this** model's own constants, not ones remembered from
a different vision model:

```rust
pub fn normalize_siglip(img: &image::RgbImage) -> Vec<f32> {
    img.pixels()
        .flat_map(|p| p.0) // [r, g, b] per pixel, interleaved
        .map(|channel| ((channel as f32 / 255.0) - 0.5) / 0.5)
        .collect()
}
```

### 2c. Patchify into the exact layout the vision tower expects

This is the step that most resembles "no equivalent in a normal CNN
pipeline": SigLIP2-NaViT doesn't take a `[C, H, W]` image tensor through a
`Conv2d` stem — it takes **pre-cut, pre-flattened patches** through a
`Linear` layer (`Siglip2VisionEmbeddings`, confirmed in `modeling_oxr.py`).
Concretely, the Python code reshapes and transposes the resized image into
`hidden_stride × hidden_stride` (here `2×2`) patch *groups* (so that later,
the vision tower's `hidden_stride**2` merge step can operate on contiguous
groups), producing a flat `[num_patches, channels * patch_size * patch_size]`
matrix, plus a `grid_thw = [grid_t, grid_h, grid_w]` tensor recording the
patch grid's shape (OXR always uses `grid_t=1` for a single still image —
the "t" dimension exists because the same vision tower also handles video).

```rust
/// Mirrors `OXRVisualTokenizer.preprocess`'s patch reshape/transpose.
/// Output: (flattened_patches [n_patches, 3*16*16], grid_thw [t, h, w]).
pub fn patchify(
    pixels: &[f32], resized_h: u32, resized_w: u32, patch_size: u32, hidden_stride: u32,
) -> (Vec<f32>, (u32, u32, u32)) {
    let (grid_h, grid_w) = (resized_h / patch_size, resized_w / patch_size);
    // Use `ndarray`'s `into_shape`/`permuted_axes` to replicate the Python
    // `reshape(...).transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)` call precisely —
    // get this axis order wrong and patches land in the wrong grid
    // position, which (unlike a plain shape mismatch) will *not* error,
    // it will just silently scramble the image. Verify by overlaying a
    // small known test image and checking patch order corresponds to
    // reading order (row-major across hidden_stride blocks).
    todo!("port the exact axis permutation from modeling_oxr.py here")
}
```

The `todo!()` is intentional: this specific 9-axis transpose is exactly the
kind of detail you should port by transcribing the Python line-by-line and
then validating numerically (dump the Python tensor for one real test image,
dump your Rust tensor for the same image, assert equal) rather than
trusting an at-a-glance Rust rewrite.

### Output of this stage

For one image: a `pixel_values` tensor of shape
`[num_patches, 3 * 16 * 16]` and a `grid_thw` of `[1, grid_h, grid_w]`. These
two feed directly into the vision tower, covered next in
[Model Port](./model-port.md).

Next: [Model Port: Vision + Text + Fusion](./model-port.md).
