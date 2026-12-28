/// <reference types="vitest/config" />
import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";
import { forwardQuestion, keysFrom, wakeUp } from "./lib/proxy";

// In development the same proxy code the Vercel functions use answers /api/ask and /api/ready, so `npm run dev`
// behaves like the deployed site. Set CITERA_API_URL and the CITERA_API_KEY variables in the shell first.
function devApi(): Plugin {
  return {
    name: "citera-dev-api",
    configureServer(server) {
      server.middlewares.use(async (req, res, next) => {
        if (req.url !== "/api/ask" && req.url !== "/api/ready") return next();
        const env = { apiUrl: process.env.CITERA_API_URL, apiKeys: keysFrom(process.env) };
        let response: Response;
        if (req.url === "/api/ready") {
          response = await wakeUp(env);
        } else {
          const chunks: Buffer[] = [];
          for await (const chunk of req) chunks.push(chunk as Buffer);
          response = await forwardQuestion(
            new Request("http://localhost/api/ask", { method: "POST", body: Buffer.concat(chunks) }),
            env,
          );
        }
        res.statusCode = response.status;
        response.headers.forEach((value, name) => res.setHeader(name, value));
        res.end(await response.text());
      });
    },
  };
}

export default defineConfig({
  plugins: [react(), devApi()],
  test: {
    environment: "jsdom",
    setupFiles: ["./src/test-setup.ts"],
  },
});
