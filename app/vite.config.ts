import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The build lands in the Python package, so `rcwa-metalens serve` ships the app without Node.
export default defineConfig({
  plugins: [react()],
  base: "./",
  build: { outDir: "../rcwa/webui/app", emptyOutDir: true },
  server: { proxy: { "/health": "http://127.0.0.1:8765", "/jobs": "http://127.0.0.1:8765", "/schema": "http://127.0.0.1:8765",
                     "/materials": "http://127.0.0.1:8765", "/runs": "http://127.0.0.1:8765", "/validation": "http://127.0.0.1:8765",
                     "/experiment-types": "http://127.0.0.1:8765" } },
});
