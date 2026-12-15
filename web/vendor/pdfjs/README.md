# Vendored PDF.js

- Package: `pdfjs-dist` 6.5.438 (Mozilla PDF.js, Apache-2.0, see `LICENSE`; the `wasm/` and `standard_fonts/` folders carry their own licence files)
- Tarball: https://registry.npmjs.org/pdfjs-dist/-/pdfjs-dist-6.5.438.tgz
- Integrity (from the registry's `dist.integrity`, checked against the downloaded tarball):
  `sha512-vg8Pw1x+AFKy4AMDvhuWl5cOYV8d698UoEANoFFhc79hqXDnZQqnOXoxw3HG907WHOg1JYOvLhP756boddFxpA==`

## What is copied (from the package root, same relative paths)

| Here | From the package |
| --- | --- |
| `build/pdf.min.mjs`, `build/pdf.worker.min.mjs` | `build/` (minified builds) |
| `web/pdf_viewer.mjs`, `web/pdf_viewer.css` | `web/` (viewer components and their style) |
| `web/images/*` | the images `pdf_viewer.css` refers to |
| `cmaps/`, `standard_fonts/`, `iccs/` | same folders (character maps, substitute fonts, colour profile) |
| `wasm/` | JBIG2, JPEG 2000 and colour-management decoders, with their no-wasm JavaScript fallbacks and licences |

Left out: source maps, `legacy/`, `types/`, the scripting sandbox (`pdf.sandbox*`, `wasm/quickjs*`: PDF JavaScript stays off), the renderer and image-decoder builds.

## Updating

1. `npm view pdfjs-dist dist.tarball dist.integrity`, download the tarball, and compare `openssl dgst -sha512 -binary file.tgz | base64` with the integrity value.
2. Unpack it in a scratch folder, replace the files listed above, and update this file.
3. Run `uv run pytest tests/test_e2e_viewer.py`. If PDF.js now needs a new Content-Security-Policy source, the viewer test reports a violation: add only what it names.
