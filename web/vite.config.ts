import { defineConfig, loadEnv } from 'vite';
import { resolve } from 'node:path';

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '');
  const target = env.STREAMQUANT_API_TARGET || 'http://127.0.0.1:8000';
  const proxy = {
    '/api': { target, changeOrigin: true },
    '/backend-health': { target, changeOrigin: true, rewrite: () => '/' },
    '/backend-docs': { target, changeOrigin: true, rewrite: () => '/docs' },
    '/openapi.json': { target, changeOrigin: true },
  };
  const appRoute = (req: {url?:string}, _res: unknown, next:()=>void) => {
    if(req.url?.split('?')[0]==='/app')req.url=req.url.replace('/app','/app/index.html');
    next();
  };
  const dashboardRoute = {
    name:'streamquant-dashboard-route',
    configureServer(server:import('vite').ViteDevServer){server.middlewares.use(appRoute);},
    configurePreviewServer(server:import('vite').PreviewServer){server.middlewares.use(appRoute);},
  };
  return { plugins:[dashboardRoute], build: { rollupOptions: { input: { landing: resolve(process.cwd(), 'index.html'), research: resolve(process.cwd(), 'research.html'), app: resolve(process.cwd(), 'app/index.html') } } }, server: { proxy }, preview: { proxy } };
});
