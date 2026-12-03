import { copyFileSync, existsSync, mkdirSync, readdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const rootDir = join(__dirname, "..");
const srcDir = join(rootDir, "node_modules", "onnxruntime-web", "dist");
const outDir = join(rootDir, "public", "ort");

if (!existsSync(srcDir)) {
  console.warn("[copy-ort] onnxruntime-web/dist not found; skipping WASM copy.");
  process.exit(0);
}

mkdirSync(outDir, { recursive: true });
let copied = 0;
for (const file of readdirSync(srcDir)) {
  if (
    file.startsWith("ort-wasm") &&
    (file.endsWith(".wasm") || file.endsWith(".mjs") || file.endsWith(".js"))
  ) {
    copyFileSync(join(srcDir, file), join(outDir, file));
    copied += 1;
  }
}
console.log(`[copy-ort] Copied ${copied} ONNX Runtime Web assets to public/ort/.`);
