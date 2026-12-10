import { defineConfig, loadEnv } from 'vite';
import { resolve } from 'node:path';

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '');
  const proxy = { '/api': { target: env.STREAMQUANT_API_TARGET || 'http://127.0.0.1:8000', changeOrigin: true } };
  return { build: { rollupOptions: { input: { landing: resolve(process.cwd(), 'index.html'), research: resolve(process.cwd(), 'research.html') } } }, server: { proxy }, preview: { proxy } };
});
