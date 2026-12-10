import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// 开发时 /api 转给本机的 FastAPI（uv run uvicorn inferagent.api.app:app --reload）
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": "http://127.0.0.1:8000" } },
});
