import { defineConfig } from 'vite';

// House pattern: the built dashboard is served from the repo via
// GitHub Pages (main branch, /docs folder). base './' keeps asset
// paths relative so they resolve under the Pages subpath
// (/tune-and-serve/). All data is bundled at build time from
// src/data.json — the site makes no runtime requests.
export default defineConfig({
  base: './',
  build: {
    outDir: '../docs',
    emptyOutDir: true,
  },
});
